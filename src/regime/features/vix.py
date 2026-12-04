"""Causal India VIX and variance risk premium features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from regime.features.registry import REGISTRY


def _vix_clean(df: pd.DataFrame) -> pd.Series:
    # Causal forward-fill up to 5 days for rare single-session VIX quote gaps
    return df["india_vix_close"].ffill(limit=5)


@REGISTRY.register(
    name="vix_level",
    group="vix",
    description="India VIX level",
    economic_rationale="Forward-looking option-implied Nifty volatility and panic barometer.",
    regime_informed="Risk-Off / Post-Shock / Risk-On",
    release_lag=0,
)
def feat_vix_level(df: pd.DataFrame) -> pd.Series:
    return _vix_clean(df)


@REGISTRY.register(
    name="vix_chg_5d",
    group="vix",
    description="5-day change in India VIX",
    economic_rationale="Rapid VIX spikes signal acute risk-off transitions; sharp drops signal post-shock relief.",
    regime_informed="Risk-Off vs Post-Shock",
    release_lag=0,
)
def feat_vix_chg_5d(df: pd.DataFrame) -> pd.Series:
    return _vix_clean(df).diff(5)


@REGISTRY.register(
    name="vix_chg_21d",
    group="vix",
    description="21-day change in India VIX",
    economic_rationale="Monthly implied volatility regime drift.",
    regime_informed="Transitional / Late-Cycle",
    release_lag=0,
)
def feat_vix_chg_21d(df: pd.DataFrame) -> pd.Series:
    return _vix_clean(df).diff(21)


@REGISTRY.register(
    name="vix_z_63d",
    group="vix",
    description="63-day causal z-score of India VIX",
    economic_rationale="Normalises VIX relative to recent quarterly baseline to flag breakout fear.",
    regime_informed="Risk-Off / Transitional",
    release_lag=0,
)
def feat_vix_z_63d(df: pd.DataFrame) -> pd.Series:
    v = _vix_clean(df)
    mu = v.rolling(63, min_periods=21).mean()
    sd = v.rolling(63, min_periods=21).std().replace(0.0, np.nan)
    return (v - mu) / sd


@REGISTRY.register(
    name="vrp_proxy",
    group="vix",
    description="Variance risk premium proxy (India VIX minus 21d realised vol pct)",
    economic_rationale="Positive VRP reflects normal risk pricing; deeply negative VRP marks acute stress.",
    regime_informed="Risk-Off / Post-Shock",
    release_lag=0,
)
def feat_vrp_proxy(df: pd.DataFrame) -> pd.Series:
    ret = np.log(df["nifty50_close"] / df["nifty50_close"].shift(1))
    rvol_pct = ret.rolling(21, min_periods=21).std() * np.sqrt(252.0) * 100.0
    return _vix_clean(df) - rvol_pct
