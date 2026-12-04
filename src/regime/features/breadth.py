"""Causal market breadth proxy features across NSE sector and cap indices."""

from __future__ import annotations

import numpy as np
import pandas as pd

from regime.features.registry import REGISTRY

SECTOR_AND_CAP_COLS = [
    "nifty_bank_close",
    "nifty_it_close",
    "nifty_auto_close",
    "nifty_pharma_close",
    "nifty_fmcg_close",
    "nifty_metal_close",
    "nifty_energy_close",
    "nifty_realty_close",
    "nifty_next50_close",
    "nifty_midcap50_close",
]


def _available_panel(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in SECTOR_AND_CAP_COLS if c in df.columns]
    return df[cols]


@REGISTRY.register(
    name="breadth_pct_pos_1d",
    group="breadth",
    description="Share of available NSE sector/cap indices with positive 1-day return",
    economic_rationale="Broad participation vs narrow defensive leadership.",
    regime_informed="Risk-On vs Late-Cycle",
    release_lag=0,
)
def feat_breadth_pct_pos_1d(df: pd.DataFrame) -> pd.Series:
    panel = _available_panel(df)
    rets = np.log(panel / panel.shift(1))
    valid = rets.notna().sum(axis=1).replace(0, np.nan)
    return (rets > 0.0).sum(axis=1) / valid


@REGISTRY.register(
    name="breadth_pct_above_20dma",
    group="breadth",
    description="Share of available NSE sector/cap indices trading above their 20-day SMA",
    economic_rationale="Detects internal market deterioration ahead of headline Nifty breakdown.",
    regime_informed="Late-Cycle / Transitional",
    release_lag=0,
)
def feat_breadth_pct_above_20dma(df: pd.DataFrame) -> pd.Series:
    panel = _available_panel(df)
    sma20 = panel.rolling(20, min_periods=20).mean()
    above = panel > sma20
    valid = sma20.notna().sum(axis=1).replace(0, np.nan)
    return above.sum(axis=1) / valid


@REGISTRY.register(
    name="breadth_pct_above_50dma",
    group="breadth",
    description="Share of available NSE sector/cap indices trading above their 50-day SMA",
    economic_rationale="Medium-term breadth confirmation separating broad rallies from narrow bubbles.",
    regime_informed="Risk-On vs Late-Cycle",
    release_lag=0,
)
def feat_breadth_pct_above_50dma(df: pd.DataFrame) -> pd.Series:
    panel = _available_panel(df)
    sma50 = panel.rolling(50, min_periods=50).mean()
    above = panel > sma50
    valid = sma50.notna().sum(axis=1).replace(0, np.nan)
    return above.sum(axis=1) / valid


@REGISTRY.register(
    name="sector_disp_21d",
    group="breadth",
    description="Cross-sectional std of 21-day returns across NSE sector/cap indices",
    economic_rationale="High dispersion marks rotation/late-cycle; correlation spikes collapse dispersion or spike stress.",
    regime_informed="Transitional / Late-Cycle",
    release_lag=0,
)
def feat_sector_disp_21d(df: pd.DataFrame) -> pd.Series:
    panel = _available_panel(df)
    ret21 = np.log(panel / panel.shift(21))
    return ret21.std(axis=1, skipna=True)
