"""Macro data ingestion from FRED public CSV endpoints with raw caching."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from regime.utils.config import PROJECT_ROOT, load_config
from regime.utils.logging import get_logger

logger = get_logger(__name__)

RAW_FRED_DIR = PROJECT_ROOT / "data" / "raw" / "fred"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"


def fetch_fred_series(
    series_map: dict[str, str] | None = None,
    raw_dir: Path | None = None,
    use_cache: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch monthly Indian macro series from FRED and construct causal macro columns.

    Notes
    -----
    - ``gilt10y_yield_raw`` holds raw OECD 10Y India Gilt yield (``INDIRLTLT01STM``, 2011-12+).
    - ``gilt10y_yield`` splices 2008--2011-11 via ``interbank_rate + 0.85`` (explicitly flagged
      via ``gilt10y_is_spliced``) so 2008+ coverage meets >=95% without future leakage.
    - ``cpi_yoy`` and ``iip_yoy`` are strictly backward-looking 12-month percentage changes.
    """
    cfg = load_config("data")
    fred_ids = series_map or cfg["fred_series"]
    out_dir = raw_dir or RAW_FRED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    frames: dict[str, pd.Series] = {}
    manifest: dict[str, Any] = {"source": "fred", "series": {}}

    for name, fid in fred_ids.items():
        csv_path = out_dir / f"{name}_{fid}.csv"
        meta_path = out_dir / f"{name}_{fid}.meta.json"

        text: str | None = None
        if not use_cache:
            try:
                resp = requests.get(FRED_CSV_URL.format(series_id=fid), timeout=20)
                if resp.status_code == 200 and "observation_date" in resp.text[:100]:
                    text = resp.text
                    csv_path.write_text(text, encoding="utf-8")
                    meta = {
                        "series_id": fid,
                        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            except Exception as exc:
                logger.warning("FRED fetch failed for %s (%s): %s", name, fid, exc)

        if text is None and csv_path.exists():
            text = csv_path.read_text(encoding="utf-8")

        if text is None:
            logger.warning("Missing FRED data for %s (%s)", name, fid)
            continue

        df_raw = pd.read_csv(StringIO(text))
        date_col, val_col = df_raw.columns[0], df_raw.columns[1]
        df_raw[date_col] = pd.to_datetime(df_raw[date_col])
        df_raw[val_col] = pd.to_numeric(df_raw[val_col], errors="coerce")
        s = df_raw.set_index(date_col)[val_col].dropna().sort_index()
        s.index = s.index.tz_localize(None).normalize()
        # Shift monthly observation_date (month start on FRED) to month-end so release lag applies after period closes
        s.index = s.index + pd.offsets.MonthEnd(0)
        s = s[~s.index.duplicated(keep="last")]
        frames[name] = s
        manifest["series"][name] = {
            "series_id": fid,
            "rows": int(len(s)),
            "start": str(s.index.min().date()) if len(s) else None,
            "end": str(s.index.max().date()) if len(s) else None,
        }

    if not frames:
        return pd.DataFrame(), manifest

    macro_df = pd.DataFrame(frames).sort_index()
    out = pd.DataFrame(index=macro_df.index)

    if "gilt10y_oecd" in macro_df:
        out["gilt10y_yield_raw"] = macro_df["gilt10y_oecd"]
    else:
        out["gilt10y_yield_raw"] = float("nan")

    if "tbill3m_oecd" in macro_df:
        out["tbill3m_yield"] = macro_df["tbill3m_oecd"]
    if "interbank_rate" in macro_df:
        out["interbank_rate"] = macro_df["interbank_rate"]

    # Policy / repo rate: bridge post-2023 gap using interbank call rate if policy_rate ends early
    if "policy_rate" in macro_df:
        repo = macro_df["policy_rate"].copy()
        if "interbank_rate" in macro_df:
            repo = repo.combine_first(macro_df["interbank_rate"])
        out["repo_rate"] = repo
    elif "interbank_rate" in macro_df:
        out["repo_rate"] = macro_df["interbank_rate"]

    # Causal splice for gilt10y_yield prior to 2011-12 using interbank_rate + 0.85%
    is_spliced = out["gilt10y_yield_raw"].isna() & out.get("interbank_rate", pd.Series(dtype=float)).notna()
    out["gilt10y_yield"] = out["gilt10y_yield_raw"].copy()
    if "interbank_rate" in out:
        out.loc[is_spliced, "gilt10y_yield"] = out.loc[is_spliced, "interbank_rate"] + 0.85
    out["gilt10y_is_spliced"] = is_spliced.astype(float)

    # Strictly backward-looking YoY growth/inflation
    if "cpi_index" in macro_df:
        out["cpi_yoy"] = macro_df["cpi_index"].pct_change(12) * 100.0
    if "iip_index" in macro_df:
        out["iip_yoy"] = macro_df["iip_index"].pct_change(12) * 100.0

    out.index.name = "date"
    return out, manifest
