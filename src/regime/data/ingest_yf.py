"""Yahoo Finance data ingestion with raw caching and offline cache fallback."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from regime.utils.config import PROJECT_ROOT, load_config
from regime.utils.logging import get_logger

logger = get_logger(__name__)

RAW_YF_DIR = PROJECT_ROOT / "data" / "raw" / "yfinance"


def _normalize_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns from yfinance and normalize date index."""
    if df.empty:
        return df
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [str(col[0]).lower() for col in out.columns]
    else:
        out.columns = [str(c).lower() for c in out.columns]
    out.index = pd.to_datetime(out.index).tz_localize(None).normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out.index.name = "date"
    return out


def fetch_yfinance_series(
    tickers: dict[str, str] | None = None,
    start_date: str | None = None,
    raw_dir: Path | None = None,
    use_cache: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Fetch OHLCV series from Yahoo Finance or load cached raw parquet files.

    Parameters
    ----------
    tickers : dict[str, str] | None
        Mapping of internal series name to Yahoo ticker symbol.
    start_date : str | None
        ISO start date (defaults to ``configs/data.yaml`` ``start_date``).
    raw_dir : Path | None
        Directory to cache raw parquet and metadata JSON.
    use_cache : bool
        If True, read cached raw parquet files without making network calls.

    Returns
    -------
    tuple[dict[str, pd.DataFrame], dict[str, Any]]
        Dictionary of series DataFrames and metadata manifest.
    """
    cfg = load_config("data")
    tickers = tickers or cfg["tickers"]
    start_date = start_date or cfg.get("start_date", "2007-01-01")
    out_dir = raw_dir or RAW_YF_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    series_map: dict[str, pd.DataFrame] = {}
    manifest: dict[str, Any] = {
        "source": "yfinance",
        "start_date": start_date,
        "tickers": {},
    }

    yf = None
    if not use_cache:
        import yfinance as _yf

        yf = _yf

    for name, symbol in tickers.items():
        pq_path = out_dir / f"{name}.parquet"
        meta_path = out_dir / f"{name}.meta.json"

        if use_cache:
            if pq_path.exists():
                df = pd.read_parquet(pq_path)
                df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
                series_map[name] = df
                if meta_path.exists():
                    manifest["tickers"][name] = json.loads(meta_path.read_text(encoding="utf-8"))
                continue
            logger.warning("Cache requested but missing %s", pq_path)
            continue

        try:
            raw = yf.download(symbol, start=start_date, progress=False, auto_adjust=False)
            df = _normalize_yf_df(raw)
            if df.empty and pq_path.exists():
                logger.warning("Empty download for %s (%s); falling back to cache", name, symbol)
                df = pd.read_parquet(pq_path)
            elif not df.empty:
                df.to_parquet(pq_path)
                meta = {
                    "symbol": symbol,
                    "rows": int(len(df)),
                    "start": str(df.index.min().date()),
                    "end": str(df.index.max().date()),
                    "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                manifest["tickers"][name] = meta
            if not df.empty:
                series_map[name] = df
                logger.info(
                    "Fetched %-20s (%s): %d rows [%s..%s]",
                    name,
                    symbol,
                    len(df),
                    df.index.min().date(),
                    df.index.max().date(),
                )
        except Exception as exc:
            logger.warning("Failed fetching %s (%s): %s", name, symbol, exc)
            if pq_path.exists():
                df = pd.read_parquet(pq_path)
                series_map[name] = df

    return series_map, manifest
