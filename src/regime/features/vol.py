"""Causal realized, Parkinson range, and downside volatility features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from regime.features.registry import REGISTRY


def _rvol(df: pd.DataFrame, window: int) -> pd.Series:
    ret = np.log(df["nifty50_close"] / df["nifty50_close"].shift(1))
    return ret.rolling(window, min_periods=window).std() * np.sqrt(252.0)


@REGISTRY.register(
    name="rvol_10d",
    group="vol",
    description="10-day annualised realized volatility",
    economic_rationale="Fast-reacting stress detector for sudden liquidity/macro shocks.",
    regime_informed="Risk-Off",
    release_lag=0,
)
def feat_rvol_10d(df: pd.DataFrame) -> pd.Series:
    return _rvol(df, 10)


@REGISTRY.register(
    name="rvol_21d",
    group="vol",
    description="21-day annualised realized volatility",
    economic_rationale="Core monthly volatility state differentiating calm Risk-On vs turbulent regimes.",
    regime_informed="All regimes",
    release_lag=0,
)
def feat_rvol_21d(df: pd.DataFrame) -> pd.Series:
    return _rvol(df, 21)


@REGISTRY.register(
    name="rvol_63d",
    group="vol",
    description="63-day annualised realized volatility",
    economic_rationale="Quarterly volatility baseline filtering short-lived noise.",
    regime_informed="Post-Shock / Late-Cycle",
    release_lag=0,
)
def feat_rvol_63d(df: pd.DataFrame) -> pd.Series:
    return _rvol(df, 63)


@REGISTRY.register(
    name="rvol_126d",
    group="vol",
    description="126-day annualised realized volatility",
    economic_rationale="Medium-term volatility anchor for volatility-of-volatility comparisons.",
    regime_informed="Post-Shock vs Risk-On",
    release_lag=0,
)
def feat_rvol_126d(df: pd.DataFrame) -> pd.Series:
    return _rvol(df, 126)


@REGISTRY.register(
    name="vol_ratio_10_63",
    group="vol",
    description="Ratio of 10-day to 63-day realized volatility",
    economic_rationale="Volatility term-structure inversion (>1 signals shock onset, <1 post-shock normalisation).",
    regime_informed="Risk-Off vs Post-Shock",
    release_lag=0,
)
def feat_vol_ratio_10_63(df: pd.DataFrame) -> pd.Series:
    return _rvol(df, 10) / _rvol(df, 63).replace(0.0, np.nan)


@REGISTRY.register(
    name="parkinson_vol_21d",
    group="vol",
    description="21-day Parkinson high-low range volatility",
    economic_rationale="Captures intraday stress and whipsaw often hidden in close-to-close returns.",
    regime_informed="Risk-Off / Transitional",
    release_lag=0,
)
def feat_parkinson_vol_21d(df: pd.DataFrame) -> pd.Series:
    hl = np.log(df["nifty50_high"] / df["nifty50_low"].replace(0.0, np.nan))
    factor = 1.0 / (4.0 * np.log(2.0))
    return np.sqrt(factor * (hl ** 2).rolling(21, min_periods=21).mean() * 252.0)


@REGISTRY.register(
    name="downside_vol_21d",
    group="vol",
    description="21-day annualised downside semi-deviation",
    economic_rationale="Isolates left-tail equity losses from upside recovery volatility.",
    regime_informed="Risk-Off vs Post-Shock",
    release_lag=0,
)
def feat_downside_vol_21d(df: pd.DataFrame) -> pd.Series:
    ret = np.log(df["nifty50_close"] / df["nifty50_close"].shift(1))
    neg = np.minimum(ret, 0.0)
    return np.sqrt((neg ** 2).rolling(21, min_periods=21).mean() * 252.0)
