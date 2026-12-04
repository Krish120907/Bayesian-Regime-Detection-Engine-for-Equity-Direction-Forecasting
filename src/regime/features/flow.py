"""Causal institutional flow and absorption ratio features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from regime.features.breadth import SECTOR_AND_CAP_COLS
from regime.features.registry import REGISTRY


def _fii_series(df: pd.DataFrame) -> pd.Series:
    return df["fii_net"].combine_first(df["fii_flow_proxy"])


def _dii_series(df: pd.DataFrame) -> pd.Series:
    return df["dii_net"].combine_first(df["dii_flow_proxy"])


@REGISTRY.register(
    name="fii_5d_sum",
    group="flow",
    description="5-day cumulative FII flow (or causal proxy)",
    economic_rationale="Short-term foreign institutional liquidity impulse.",
    regime_informed="Risk-Off vs Risk-On",
    release_lag=0,
)
def feat_fii_5d_sum(df: pd.DataFrame) -> pd.Series:
    return _fii_series(df).rolling(5, min_periods=1).sum()


@REGISTRY.register(
    name="fii_21d_sum",
    group="flow",
    description="21-day cumulative FII flow (or causal proxy)",
    economic_rationale="Monthly foreign institutional positioning wave.",
    regime_informed="Risk-Off / Transitional / Risk-On",
    release_lag=0,
)
def feat_fii_21d_sum(df: pd.DataFrame) -> pd.Series:
    return _fii_series(df).rolling(21, min_periods=5).sum()


@REGISTRY.register(
    name="dii_5d_sum",
    group="flow",
    description="5-day cumulative DII flow (or causal proxy)",
    economic_rationale="Domestic institutional dip-buying / SIP absorption during foreign outflows.",
    regime_informed="Post-Shock / Transitional",
    release_lag=0,
)
def feat_dii_5d_sum(df: pd.DataFrame) -> pd.Series:
    return _dii_series(df).rolling(5, min_periods=1).sum()


@REGISTRY.register(
    name="flow_balance_21d",
    group="flow",
    description="21-day net institutional flow balance (FII + DII)",
    economic_rationale="Aggregate institutional net demand vs supply.",
    regime_informed="Risk-On vs Risk-Off",
    release_lag=0,
)
def feat_flow_balance_21d(df: pd.DataFrame) -> pd.Series:
    return (_fii_series(df) + _dii_series(df)).rolling(21, min_periods=5).sum()


@REGISTRY.register(
    name="flow_divergence_bool",
    group="flow",
    description="Indicator (DII_5d > 0) & (FII_5d < 0)",
    economic_rationale="Marks Indian structural regime where DII/SIP inflows absorb FII selling.",
    regime_informed="Post-Shock / Transitional",
    release_lag=0,
)
def feat_flow_divergence_bool(df: pd.DataFrame) -> pd.Series:
    fii5 = _fii_series(df).rolling(5, min_periods=1).sum()
    dii5 = _dii_series(df).rolling(5, min_periods=1).sum()
    return ((dii5 > 0.0) & (fii5 < 0.0)).astype(float)


@REGISTRY.register(
    name="flow_divergence_cont",
    group="flow",
    description="Continuous 21-day flow divergence (DII - FII) scaled by rolling std",
    economic_rationale="Intensity of domestic vs foreign institutional tug-of-war.",
    regime_informed="Transitional / Late-Cycle",
    release_lag=0,
)
def feat_flow_divergence_cont(df: pd.DataFrame) -> pd.Series:
    diff = _dii_series(df).rolling(21, min_periods=5).sum() - _fii_series(df).rolling(21, min_periods=5).sum()
    sd = diff.rolling(63, min_periods=21).std().replace(0.0, np.nan)
    return diff / sd


@REGISTRY.register(
    name="fpi_z_60d",
    group="flow",
    description="60-day causal z-score of 5-day FII flow",
    economic_rationale="Normalised foreign flow extreme detector.",
    regime_informed="Risk-Off / Post-Shock",
    release_lag=0,
)
def feat_fpi_z_60d(df: pd.DataFrame) -> pd.Series:
    f5 = _fii_series(df).rolling(5, min_periods=1).sum()
    mu = f5.rolling(60, min_periods=20).mean()
    sd = f5.rolling(60, min_periods=20).std().replace(0.0, np.nan)
    return (f5 - mu) / sd


@REGISTRY.register(
    name="absorption_ratio_21d",
    group="flow",
    description="Kritzman 21-day absorption ratio (PC1 variance share across sector returns)",
    economic_rationale="High PC1 dominance indicates systemic coupling / fragility before crashes.",
    regime_informed="Risk-Off / Late-Cycle",
    release_lag=0,
)
def feat_absorption_ratio_21d(df: pd.DataFrame) -> pd.Series:
    cols = [c for c in SECTOR_AND_CAP_COLS if c in df.columns]
    rets = np.log(df[cols] / df[cols].shift(1))
    arr = rets.to_numpy(dtype=float)
    out = np.full(len(df), np.nan, dtype=float)
    window = 21
    for i in range(window - 1, len(df)):
        sub = arr[i - window + 1 : i + 1]
        valid_cols = np.sum(~np.isnan(sub), axis=0) >= 15
        if valid_cols.sum() < 3:
            continue
        sub_c = sub[:, valid_cols]
        # Drop rows with any NaN in valid subset
        mask = ~np.any(np.isnan(sub_c), axis=1)
        sub_c = sub_c[mask]
        if len(sub_c) < 12:
            continue
        cov = np.cov(sub_c, rowvar=False)
        tot_var = float(np.trace(cov))
        if tot_var <= 1e-12:
            continue
        eigvals = np.linalg.eigvalsh(cov)
        out[i] = float(eigvals[-1] / tot_var)
    return pd.Series(out, index=df.index)
