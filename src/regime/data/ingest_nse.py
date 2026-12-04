"""NSE institutional FII/DII ingestion with manual CSV support and graceful fallback."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from regime.utils.config import PROJECT_ROOT
from regime.utils.logging import get_logger

logger = get_logger(__name__)

RAW_NSE_DIR = PROJECT_ROOT / "data" / "raw" / "nse"
MANUAL_FII_PATH = PROJECT_ROOT / "data" / "raw" / "manual" / "fii_dii.csv"


def fetch_fii_dii(
    raw_dir: Path | None = None,
    manual_path: Path | None = None,
    use_cache: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load FII/DII flows from manual CSV if provided, else fetch NSE provisional latest day.

    Returns an empty DataFrame with metadata if full history is unavailable so the
    downstream pipeline can construct and flag a documented market-observable proxy.
    """
    out_dir = raw_dir or RAW_NSE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    m_path = manual_path or MANUAL_FII_PATH
    cache_pq = out_dir / "fii_dii_provisional.parquet"

    manifest: dict[str, Any] = {"source": "nse_fii_dii", "manual_used": False, "rows": 0}

    if m_path.exists():
        df = pd.read_csv(m_path)
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
        df = df.set_index("date").sort_index()
        cols = [c for c in ["fii_net", "dii_net"] if c in df.columns]
        if cols:
            manifest["manual_used"] = True
            manifest["rows"] = int(len(df))
            return df[cols].astype(float), manifest

    records: list[dict[str, Any]] = []
    if cache_pq.exists():
        existing = pd.read_parquet(cache_pq)
        existing.index = pd.to_datetime(existing.index).tz_localize(None).normalize()
    else:
        existing = pd.DataFrame(columns=["fii_net", "dii_net"])

    if not use_cache:
        session = requests.Session()
        session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "Chrome/120.0.0.0 Safari/537.36"
                ),
                "Accept": "application/json",
            }
        )
        try:
            session.get("https://www.nseindia.com", timeout=10)
            resp = session.get("https://www.nseindia.com/api/fiidiiTradeReact", timeout=10)
            if resp.status_code == 200:
                payload = resp.json()
                row_date = None
                fii_val = None
                dii_val = None
                for item in payload:
                    row_date = pd.to_datetime(item["date"]).tz_localize(None).normalize()
                    cat = str(item.get("category", "")).upper()
                    net = float(item.get("netValue", 0.0))
                    if "FII" in cat or "FPI" in cat:
                        fii_val = net
                    elif "DII" in cat:
                        dii_val = net
                if row_date is not None:
                    records.append({"date": row_date, "fii_net": fii_val, "dii_net": dii_val})
                meta = {"downloaded_at_utc": datetime.now(timezone.utc).isoformat()}
                (out_dir / "fii_dii.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning("NSE fiidiiTradeReact fetch failed (non-fatal): %s", exc)

    if records:
        new_df = pd.DataFrame(records).set_index("date")
        combined = pd.concat([existing, new_df])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        combined.to_parquet(cache_pq)
        existing = combined

    manifest["rows"] = int(len(existing))
    return existing, manifest
