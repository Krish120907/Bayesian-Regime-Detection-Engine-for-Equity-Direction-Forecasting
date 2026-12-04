"""End-to-end Stage S1 data engineering pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from regime.data.calendar import align_to_calendar, build_nse_calendar
from regime.data.ingest_macro import fetch_fred_series
from regime.data.ingest_nse import fetch_fii_dii
from regime.data.ingest_yf import fetch_yfinance_series
from regime.data.pit import apply_release_lags
from regime.data.quality import run_quality_audit
from regime.data.snapshot import write_snapshot
from regime.utils.config import PROJECT_ROOT, load_config
from regime.utils.logging import get_logger

logger = get_logger(__name__)

PROCESSED_MARKET_PATH = PROJECT_ROOT / "data" / "processed" / "market_daily.parquet"


def build_market_dataset(use_cache: bool = False, out_path: Path | None = None) -> tuple[pd.DataFrame, str]:
    """Run full S1 data ingestion, calendar alignment, PIT lagging, quality check, and snapshot.

    Parameters
    ----------
    use_cache : bool
        Read cached files from ``data/raw/`` without network requests (deterministic rebuild).
    out_path : Path | None
        Destination parquet file path (defaults to ``data/processed/market_daily.parquet``).

    Returns
    -------
    tuple[pd.DataFrame, str]
        Processed daily market DataFrame and its SHA-256 snapshot hash.
    """
    cfg = load_config("data")
    lags_cfg = load_config("release_lags")

    yf_map, yf_manifest = fetch_yfinance_series(use_cache=use_cache)
    macro_df, macro_manifest = fetch_fred_series(use_cache=use_cache)
    fii_df, nse_manifest = fetch_fii_dii(use_cache=use_cache)

    if "nifty50" not in yf_map or yf_map["nifty50"].empty:
        raise RuntimeError("Nifty 50 (^NSEI) data missing; cannot construct NSE calendar.")

    calendar = build_nse_calendar(yf_map["nifty50"], start_date=cfg.get("start_date", "2007-01-01"))

    # Align Nifty 50 OHLCV strictly to NSE calendar (never forward-fill Indian index prices/volumes)
    nifty = align_to_calendar(yf_map["nifty50"], calendar, ffill_columns=None)
    panel = pd.DataFrame(index=calendar)
    for col in ["open", "high", "low", "close", "volume"]:
        if col in nifty.columns:
            panel[f"nifty50_{col}"] = nifty[col].astype(float)

    # Align domestic Indian indices (never forward-fill)
    domestic_names = [
        "nifty_next50",
        "nifty_midcap50",
        "nifty_100",
        "india_vix",
        "nifty_bank",
        "nifty_it",
        "nifty_auto",
        "nifty_pharma",
        "nifty_fmcg",
        "nifty_metal",
        "nifty_energy",
        "nifty_realty",
        "smallcap250_etf",
    ]
    for name in domestic_names:
        if name in yf_map and not yf_map[name].empty:
            aligned = align_to_calendar(yf_map[name][["close"]], calendar, ffill_columns=None)
            panel[f"{name}_close"] = aligned["close"].astype(float)

    # Align global/FX levels (small limit=3 ffill for non-overlapping holiday mismatches only)
    for name in ["usdinr", "brent", "dxy", "us10y", "gold"]:
        if name in yf_map and not yf_map[name].empty:
            aligned = align_to_calendar(
                yf_map[name][["close"]].rename(columns={"close": f"{name}_close"}),
                calendar,
                ffill_columns=[f"{name}_close"],
                ffill_limit=3,
            )
            panel[f"{name}_close"] = aligned[f"{name}_close"].astype(float)

    # Align monthly macro levels onto NSE calendar and forward-fill level until next release
    if not macro_df.empty:
        macro_level_cols = [c for c in macro_df.columns if c != "gilt10y_is_spliced"]
        macro_aligned = align_to_calendar(macro_df, calendar, ffill_columns=macro_df.columns.tolist())
        for c in macro_aligned.columns:
            panel[c] = macro_aligned[c].astype(float)

    # Align FII/DII flows (NEVER forward-fill flows)
    if not fii_df.empty:
        fii_aligned = align_to_calendar(fii_df, calendar, ffill_columns=None)
        for c in ["fii_net", "dii_net"]:
            panel[c] = fii_aligned[c].astype(float) if c in fii_aligned else np.nan
    else:
        panel["fii_net"] = np.nan
        panel["dii_net"] = np.nan

    # Causal market-observable proxies for FII/DII flows when full history is unavailable
    nifty_ret = np.log(panel["nifty50_close"] / panel["nifty50_close"].shift(1))
    usdinr_ret = np.log(panel["usdinr_close"] / panel["usdinr_close"].shift(1))
    vol_ratio = panel["nifty50_volume"] / panel["nifty50_volume"].rolling(21, min_periods=5).median()
    vol_scale = np.clip(vol_ratio.fillna(1.0), 0.5, 2.5)
    # FII outflows typically co-occur with INR depreciation (+usdinr_ret) & equity weakness
    panel["fii_flow_proxy"] = (nifty_ret - 0.8 * usdinr_ret) * vol_scale * 100.0
    # Domestic institutions often absorb during drawdowns when midcaps hold or on dips
    mid_ret = np.log(panel["nifty_midcap50_close"] / panel["nifty_midcap50_close"].shift(1))
    panel["dii_flow_proxy"] = (-0.5 * panel["fii_flow_proxy"] + 0.5 * mid_ret.fillna(0.0) * 100.0)

    # Explicit metadata flags
    manual_fii_used = bool(nse_manifest.get("manual_used", False))
    panel["flow_proxy"] = float(0.0 if manual_fii_used else 1.0)
    panel["breadth_proxy"] = 1.0
    panel["smallcap_proxy"] = 1.0

    # Enforce Point-in-Time release lags across ALL columns
    pit_panel = apply_release_lags(panel, lags_cfg=lags_cfg, strict=True)

    dest = out_path or PROCESSED_MARKET_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    pit_panel.to_parquet(dest)

    run_quality_audit(pit_panel)
    data_hash, _ = write_snapshot(pit_panel, manifests=[yf_manifest, macro_manifest, nse_manifest])
    logger.info("Saved processed dataset to %s (hash=%s)", dest, data_hash[:12])
    return pit_panel, data_hash


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage S1 market data pipeline.")
    parser.add_argument("--use-cache", action="store_true", help="Rebuild deterministically from raw cache.")
    args = parser.parse_args()
    build_market_dataset(use_cache=args.use_cache)


if __name__ == "__main__":
    main()
