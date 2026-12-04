"""Causal multi-horizon return features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from regime.features.registry import REGISTRY


def _log_ret(s: pd.Series, window: int) -> pd.Series:
    return np.log(s / s.shift(window))


@REGISTRY.register(
    name="ret_1d",
    group="returns",
    description="1-day Nifty 50 log return",
    economic_rationale="Captures immediate daily return shocks and directional pressure.",
    regime_informed="Risk-Off vs Risk-On",
    release_lag=0,
)
def feat_ret_1d(df: pd.DataFrame) -> pd.Series:
    return _log_ret(df["nifty50_close"], 1)


@REGISTRY.register(
    name="ret_5d",
    group="returns",
    description="5-day (1-week) Nifty 50 log return",
    economic_rationale="Captures short-term selloffs and sharp post-shock rebounds.",
    regime_informed="Post-Shock vs Risk-Off",
    release_lag=0,
)
def feat_ret_5d(df: pd.DataFrame) -> pd.Series:
    return _log_ret(df["nifty50_close"], 5)


@REGISTRY.register(
    name="ret_21d",
    group="returns",
    description="21-day (1-month) Nifty 50 log return",
    economic_rationale="Primary monthly equity trend signal separating bull and drawdown phases.",
    regime_informed="All regimes",
    release_lag=0,
)
def feat_ret_21d(df: pd.DataFrame) -> pd.Series:
    return _log_ret(df["nifty50_close"], 21)


@REGISTRY.register(
    name="ret_63d",
    group="returns",
    description="63-day (1-quarter) Nifty 50 log return",
    economic_rationale="Intermediate cyclical momentum identifying sustained expansions vs contractions.",
    regime_informed="Risk-On / Late-Cycle / Risk-Off",
    release_lag=0,
)
def feat_ret_63d(df: pd.DataFrame) -> pd.Series:
    return _log_ret(df["nifty50_close"], 63)


@REGISTRY.register(
    name="ret_126d",
    group="returns",
    description="126-day (6-month) Nifty 50 log return",
    economic_rationale="Medium-term cycle positioning and late-cycle deceleration detection.",
    regime_informed="Late-Cycle vs Post-Shock",
    release_lag=0,
)
def feat_ret_126d(df: pd.DataFrame) -> pd.Series:
    return _log_ret(df["nifty50_close"], 126)
