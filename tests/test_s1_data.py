"""Stage S1 unit and acceptance tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from regime.data.calendar import align_to_calendar, build_nse_calendar
from regime.data.pit import apply_release_lags
from regime.data.pipeline import PROCESSED_MARKET_PATH, build_market_dataset
from regime.data.snapshot import compute_dataset_hash
from regime.utils.config import PROJECT_ROOT, load_config


@pytest.mark.unit
def test_calendar_matches_nifty_sessions() -> None:
    dates = pd.date_range("2020-01-01", periods=10, freq="B")
    nifty = pd.DataFrame({"close": np.arange(10, dtype=float) + 100.0}, index=dates)
    nifty.iloc[3] = np.nan
    cal = build_nse_calendar(nifty)
    assert len(cal) == 9
    assert dates[3] not in cal


@pytest.mark.unit
def test_pit_covers_all_columns_and_no_leakage() -> None:
    lags_cfg = load_config("release_lags")
    dates = pd.date_range("2022-01-03", periods=40, freq="B")
    df = pd.DataFrame(
        {
            "nifty50_close": np.linspace(17000, 18000, 40),
            "cpi_yoy": np.linspace(5.0, 6.0, 40),
            "dxy_close": np.linspace(95.0, 97.0, 40),
        },
        index=dates,
    )
    lagged = apply_release_lags(df, lags_cfg=lags_cfg, strict=True)
    # Truncate raw input at t=25 and verify lagged row at t=25 is identical
    t_idx = 25
    lagged_trunc = apply_release_lags(df.iloc[: t_idx + 1], lags_cfg=lags_cfg, strict=True)
    pd.testing.assert_series_equal(lagged.iloc[t_idx], lagged_trunc.iloc[t_idx])
    # Verify cpi_yoy actually shifted by 9 trading days
    assert np.isnan(lagged["cpi_yoy"].iloc[8])
    assert lagged["cpi_yoy"].iloc[9] == pytest.approx(df["cpi_yoy"].iloc[0])


@pytest.mark.unit
def test_no_ffill_returns() -> None:
    cal = pd.date_range("2023-01-02", periods=6, freq="B")
    flows = pd.DataFrame({"fii_net": [100.0, -50.0]}, index=[cal[0], cal[3]])
    aligned = align_to_calendar(flows, cal, ffill_columns=None)
    assert aligned["fii_net"].isna().sum() == 4
    assert aligned["fii_net"].iloc[1] != 100.0


@pytest.mark.unit
def test_snapshot_reproducible() -> None:
    if not PROCESSED_MARKET_PATH.exists():
        pytest.skip("Processed market data not yet built")
    df = pd.read_parquet(PROCESSED_MARKET_PATH)
    h1 = compute_dataset_hash(df)
    rebuilt_df, h2 = build_market_dataset(use_cache=True)
    assert h1 == h2
    assert len(rebuilt_df) == len(df)


@pytest.mark.acceptance
def test_s1_data_acceptance() -> None:
    """Required columns have >= 95% coverage from 2008 onward, calendar aligned, quality written."""
    assert PROCESSED_MARKET_PATH.exists(), "Run `make data` first"
    df = pd.read_parquet(PROCESSED_MARKET_PATH)
    cfg = load_config("data")
    lags_cfg = load_config("release_lags")

    # Every column in processed parquet must be covered by release_lags.yaml
    missing_lags = [c for c in df.columns if c not in lags_cfg["columns"]]
    assert not missing_lags, f"Columns missing in release_lags.yaml: {missing_lags}"

    # No duplicate dates, monotonic increasing index
    assert df.index.is_monotonic_increasing
    assert not df.index.has_duplicates

    # Coverage >= 95% from 2008 onward for required columns
    cov_start = pd.Timestamp(cfg["coverage_check_start"])
    sub = df.loc[df.index >= cov_start]
    min_cov = float(cfg["min_required_coverage"])
    for col in cfg["required_columns"]:
        assert col in sub.columns, f"Missing required column: {col}"
        cov = float(sub[col].notna().mean())
        assert cov >= min_cov, f"{col} coverage {cov:.3f} < {min_cov}"

    assert (PROJECT_ROOT / "reports" / "tables" / "data_quality.csv").exists()
    assert (PROJECT_ROOT / "data" / "snapshots" / "latest.json").exists()
