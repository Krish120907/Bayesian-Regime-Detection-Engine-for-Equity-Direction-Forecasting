"""Causal capitalization-segment relative performance features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from regime.features.registry import REGISTRY


@REGISTRY.register(
    name="mid_large_spread_5d",
    group="capseg",
    description="5-day log return spread: Nifty Midcap 50 minus Nifty 50",
    economic_rationale="Fast risk-appetite shift across domestic mid-cap vs flagship large-cap.",
    regime_informed="Post-Shock / Risk-On vs Risk-Off",
    release_lag=0,
)
def feat_mid_large_spread_5d(df: pd.DataFrame) -> pd.Series:
    r_mid = np.log(df["nifty_midcap50_close"] / df["nifty_midcap50_close"].shift(5))
    r_lrg = np.log(df["nifty50_close"] / df["nifty50_close"].shift(5))
    return r_mid - r_lrg


@REGISTRY.register(
    name="mid_large_spread_21d",
    group="capseg",
    description="21-day log return spread: Nifty Midcap 50 minus Nifty 50",
    economic_rationale="Measures domestic liquidity breadth vs large-cap flight-to-safety.",
    regime_informed="Late-Cycle / Risk-Off",
    release_lag=0,
)
def feat_mid_large_spread_21d(df: pd.DataFrame) -> pd.Series:
    r_mid = np.log(df["nifty_midcap50_close"] / df["nifty_midcap50_close"].shift(21))
    r_lrg = np.log(df["nifty50_close"] / df["nifty50_close"].shift(21))
    return r_mid - r_lrg


@REGISTRY.register(
    name="mid_large_spread_63d",
    group="capseg",
    description="63-day log return spread: Nifty Midcap 50 minus Nifty 50",
    economic_rationale="Quarterly cap-tier leadership rotation.",
    regime_informed="Risk-On vs Late-Cycle",
    release_lag=0,
)
def feat_mid_large_spread_63d(df: pd.DataFrame) -> pd.Series:
    r_mid = np.log(df["nifty_midcap50_close"] / df["nifty_midcap50_close"].shift(63))
    r_lrg = np.log(df["nifty50_close"] / df["nifty50_close"].shift(63))
    return r_mid - r_lrg


@REGISTRY.register(
    name="next50_large_spread_21d",
    group="capseg",
    description="21-day log return spread: Nifty Next 50 minus Nifty 50",
    economic_rationale="High-beta large-cap tier relative momentum.",
    regime_informed="Post-Shock / Risk-On",
    release_lag=0,
)
def feat_next50_large_spread_21d(df: pd.DataFrame) -> pd.Series:
    r_nxt = np.log(df["nifty_next50_close"] / df["nifty_next50_close"].shift(21))
    r_lrg = np.log(df["nifty50_close"] / df["nifty50_close"].shift(21))
    return r_nxt - r_lrg


@REGISTRY.register(
    name="cap_momentum_z_63d",
    group="capseg",
    description="63-day causal z-score of 21-day mid-vs-large spread",
    economic_rationale="Detects frothy midcap outperformance (late-cycle) vs violent deleveraging.",
    regime_informed="Late-Cycle / Risk-Off",
    release_lag=0,
)
def feat_cap_momentum_z_63d(df: pd.DataFrame) -> pd.Series:
    sp = feat_mid_large_spread_21d(df)
    mu = sp.rolling(63, min_periods=21).mean()
    sd = sp.rolling(63, min_periods=21).std().replace(0.0, np.nan)
    return (sp - mu) / sd
