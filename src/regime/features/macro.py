"""Causal Indian macroeconomic and FX features (already PIT-lagged in market_daily)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from regime.features.registry import REGISTRY


@REGISTRY.register(
    name="gilt10y_level",
    group="macro",
    description="India 10-year Gilt yield level (PIT-lagged)",
    economic_rationale="Long-end sovereign financing cost and inflation expectations.",
    regime_informed="Late-Cycle / Risk-Off",
    release_lag=5,
)
def feat_gilt10y_level(df: pd.DataFrame) -> pd.Series:
    return df["gilt10y_yield"]


@REGISTRY.register(
    name="gilt10y_chg_21d",
    group="macro",
    description="21-day change in India 10-year Gilt yield",
    economic_rationale="Yield spikes tighten financial conditions and weigh on equity multiples.",
    regime_informed="Risk-Off / Late-Cycle",
    release_lag=5,
)
def feat_gilt10y_chg_21d(df: pd.DataFrame) -> pd.Series:
    return df["gilt10y_yield"].diff(21)


@REGISTRY.register(
    name="gilt10y_chg_63d",
    group="macro",
    description="63-day change in India 10-year Gilt yield",
    economic_rationale="Quarterly bond-market tightening or easing impulse.",
    regime_informed="Post-Shock / Late-Cycle",
    release_lag=5,
)
def feat_gilt10y_chg_63d(df: pd.DataFrame) -> pd.Series:
    return df["gilt10y_yield"].diff(63)


@REGISTRY.register(
    name="usdinr_ret_5d",
    group="macro",
    description="5-day log change in USD/INR",
    economic_rationale="Rapid INR depreciation signals capital flight / external risk-off pressure.",
    regime_informed="Risk-Off",
    release_lag=0,
)
def feat_usdinr_ret_5d(df: pd.DataFrame) -> pd.Series:
    return np.log(df["usdinr_close"] / df["usdinr_close"].shift(5))


@REGISTRY.register(
    name="usdinr_ret_21d",
    group="macro",
    description="21-day log change in USD/INR",
    economic_rationale="Monthly FX trend impacting FII USD-denominated returns and imported inflation.",
    regime_informed="Risk-Off / Transitional",
    release_lag=0,
)
def feat_usdinr_ret_21d(df: pd.DataFrame) -> pd.Series:
    return np.log(df["usdinr_close"] / df["usdinr_close"].shift(21))


@REGISTRY.register(
    name="term_spread_proxy",
    group="macro",
    description="India 10Y Gilt yield minus policy/repo rate proxy",
    economic_rationale="Yield curve slope reflecting monetary stance and growth expectations.",
    regime_informed="Post-Shock / Late-Cycle",
    release_lag=5,
)
def feat_term_spread_proxy(df: pd.DataFrame) -> pd.Series:
    return df["gilt10y_yield"] - df["repo_rate"]


@REGISTRY.register(
    name="real_rate_proxy",
    group="macro",
    description="Policy/repo rate minus PIT-lagged CPI YoY inflation",
    economic_rationale="Real monetary tightness governing domestic liquidity and credit growth.",
    regime_informed="Late-Cycle / Risk-Off",
    release_lag=9,
)
def feat_real_rate_proxy(df: pd.DataFrame) -> pd.Series:
    return df["repo_rate"] - df["cpi_yoy"]


@REGISTRY.register(
    name="brent_ret_21d",
    group="macro",
    description="21-day log return of Brent crude oil",
    economic_rationale="India is a net oil importer; crude surges pressure CAD, INR, and RBI stance.",
    regime_informed="Late-Cycle / Risk-Off",
    release_lag=0,
)
def feat_brent_ret_21d(df: pd.DataFrame) -> pd.Series:
    s = df["brent_close"].ffill(limit=5)
    return np.log(s / s.shift(21))


@REGISTRY.register(
    name="cpi_yoy_level",
    group="macro",
    description="India CPI YoY inflation (PIT-lagged)",
    economic_rationale="Inflation regime governing RBI tightening risk.",
    regime_informed="Late-Cycle",
    release_lag=9,
)
def feat_cpi_yoy_level(df: pd.DataFrame) -> pd.Series:
    return df["cpi_yoy"]
