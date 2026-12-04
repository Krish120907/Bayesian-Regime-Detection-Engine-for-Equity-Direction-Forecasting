"""Causal global rates, USD, and commodity features (PIT-lagged)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from regime.features.registry import REGISTRY


@REGISTRY.register(
    name="us10y_chg_21d",
    group="global",
    description="21-day change in US 10-year Treasury yield (lagged 1d)",
    economic_rationale="Global discount-rate shock driving EM/Indian FII outflows.",
    regime_informed="Risk-Off / Late-Cycle",
    release_lag=1,
)
def feat_us10y_chg_21d(df: pd.DataFrame) -> pd.Series:
    return df["us10y_close"].diff(21)


@REGISTRY.register(
    name="dxy_ret_21d",
    group="global",
    description="21-day log return of US Dollar Index (DXY, lagged 1d)",
    economic_rationale="Strong USD tightens global dollar liquidity and pressures EM equities.",
    regime_informed="Risk-Off vs Risk-On",
    release_lag=1,
)
def feat_dxy_ret_21d(df: pd.DataFrame) -> pd.Series:
    return np.log(df["dxy_close"] / df["dxy_close"].shift(21))


@REGISTRY.register(
    name="gold_ret_21d",
    group="global",
    description="21-day log return of Gold futures (lagged 1d)",
    economic_rationale="Safe-haven demand during macro stress and geopolitical uncertainty.",
    regime_informed="Risk-Off / Transitional",
    release_lag=1,
)
def feat_gold_ret_21d(df: pd.DataFrame) -> pd.Series:
    return np.log(df["gold_close"] / df["gold_close"].shift(21))


@REGISTRY.register(
    name="nifty_us10y_corr_63d",
    group="global",
    description="63-day rolling correlation between Nifty 50 daily return and US 10Y yield change",
    economic_rationale="Sign flip from positive (growth-led) to negative (rate-shock) flags regime shift.",
    regime_informed="Transitional / Late-Cycle",
    release_lag=1,
)
def feat_nifty_us10y_corr_63d(df: pd.DataFrame) -> pd.Series:
    r_nifty = np.log(df["nifty50_close"] / df["nifty50_close"].shift(1))
    d_us10y = df["us10y_close"].diff(1)
    return r_nifty.rolling(63, min_periods=30).corr(d_us10y)
