"""Causal trend, moving-average, and drawdown features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from regime.features.registry import REGISTRY


@REGISTRY.register(
    name="price_vs_sma20",
    group="trend",
    description="Log ratio of Nifty 50 close to 20-day SMA",
    economic_rationale="Measures short-term tactical stretch above/below monthly trend.",
    regime_informed="Post-Shock / Transitional",
    release_lag=0,
)
def feat_price_vs_sma20(df: pd.DataFrame) -> pd.Series:
    sma = df["nifty50_close"].rolling(20, min_periods=20).mean()
    return np.log(df["nifty50_close"] / sma)


@REGISTRY.register(
    name="price_vs_sma50",
    group="trend",
    description="Log ratio of Nifty 50 close to 50-day SMA",
    economic_rationale="Identifies medium-term trend breakdowns and recovery crossovers.",
    regime_informed="Transitional / Risk-Off",
    release_lag=0,
)
def feat_price_vs_sma50(df: pd.DataFrame) -> pd.Series:
    sma = df["nifty50_close"].rolling(50, min_periods=50).mean()
    return np.log(df["nifty50_close"] / sma)


@REGISTRY.register(
    name="price_vs_sma200",
    group="trend",
    description="Log ratio of Nifty 50 close to 200-day SMA",
    economic_rationale="Structural bull/bear boundary widely tracked by institutional allocators.",
    regime_informed="Risk-Off vs Risk-On",
    release_lag=0,
)
def feat_price_vs_sma200(df: pd.DataFrame) -> pd.Series:
    sma = df["nifty50_close"].rolling(200, min_periods=200).mean()
    return np.log(df["nifty50_close"] / sma)


@REGISTRY.register(
    name="sma_20_50_spread",
    group="trend",
    description="Log ratio of 20-day SMA to 50-day SMA",
    economic_rationale="Trend acceleration/deceleration crossover indicator.",
    regime_informed="Late-Cycle / Post-Shock",
    release_lag=0,
)
def feat_sma_20_50_spread(df: pd.DataFrame) -> pd.Series:
    sma20 = df["nifty50_close"].rolling(20, min_periods=20).mean()
    sma50 = df["nifty50_close"].rolling(50, min_periods=50).mean()
    return np.log(sma20 / sma50)


@REGISTRY.register(
    name="drawdown_252d",
    group="trend",
    description="Trailing 252-day drawdown from rolling peak",
    economic_rationale="Quantifies stress depth; separates deep Risk-Off/Post-Shock from Late-Cycle.",
    regime_informed="Risk-Off / Post-Shock",
    release_lag=0,
)
def feat_drawdown_252d(df: pd.DataFrame) -> pd.Series:
    roll_max = df["nifty50_close"].rolling(252, min_periods=20).max()
    return df["nifty50_close"] / roll_max - 1.0
