"""Ordinal 5-regime state mapping using multi-feature economic signatures."""

from __future__ import annotations

import numpy as np
import pandas as pd

from regime import REGIME_NAMES


def compute_state_signatures(
    features_df: pd.DataFrame,
    states: np.ndarray,
    n_states: int = 5,
) -> pd.DataFrame:
    """Compute per-state mean return, volatility, VIX, drawdown, and breadth signatures."""
    df = pd.DataFrame({"state": states}, index=features_df.index)
    sig_cols = {
        "ret_21d": "ret_21d",
        "ret_5d": "ret_5d",
        "rvol_21d": "rvol_21d",
        "vix_level": "vix_level",
        "drawdown_252d": "drawdown_252d",
        "breadth_pct_above_50dma": "breadth_pct_above_50dma",
    }
    for out_col, src_col in sig_cols.items():
        if src_col in features_df.columns:
            df[out_col] = features_df[src_col]
        else:
            df[out_col] = 0.0

    grouped = df.groupby("state").mean()
    # Ensure all states 0..n_states-1 exist
    grouped = grouped.reindex(range(n_states)).fillna(0.0)
    grouped["count"] = df.groupby("state").size().reindex(range(n_states)).fillna(0).astype(int)
    return grouped


def _zscore_col(s: pd.Series) -> pd.Series:
    sd = float(s.std(ddof=0))
    if sd < 1e-12 or np.isnan(sd):
        return pd.Series(0.0, index=s.index)
    return (s - float(s.mean())) / sd


def map_states_to_regimes(
    features_df: pd.DataFrame,
    raw_states: np.ndarray,
    n_states: int = 5,
) -> tuple[dict[int, int], pd.DataFrame]:
    """Map raw HMM state IDs to ordinal regimes ``0=Risk-Off .. 4=Risk-On``.

    Uses a multi-feature Risk-On composite signature:
    ``+ ret_21d - rvol_21d - vix_level + drawdown_252d + breadth_pct_above_50dma``
    ranked across the ``n_states`` empirical state centroids.
    """
    sig = compute_state_signatures(features_df, raw_states, n_states=n_states)
    score = (
        1.2 * _zscore_col(sig["ret_21d"])
        - 1.0 * _zscore_col(sig["rvol_21d"])
        - 0.8 * _zscore_col(sig["vix_level"])
        + 0.8 * _zscore_col(sig["drawdown_252d"])
        + 0.8 * _zscore_col(sig["breadth_pct_above_50dma"])
    )
    sig["risk_on_score"] = score
    ordered_raw_states = score.sort_values(ascending=True).index.tolist()
    mapping = {int(raw_s): int(ordinal_idx) for ordinal_idx, raw_s in enumerate(ordered_raw_states)}
    sig["mapped_regime"] = [mapping[int(s)] for s in sig.index]
    sig["regime_name"] = [REGIME_NAMES[m] if m < len(REGIME_NAMES) else str(m) for m in sig["mapped_regime"]]
    return mapping, sig


def apply_state_mapping(probs_raw: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    """Reorder columns of a ``(N, K)`` probability array according to ``raw -> ordinal`` mapping."""
    k = probs_raw.shape[1]
    out = np.zeros_like(probs_raw)
    for raw_s, ord_s in mapping.items():
        out[:, ord_s] = probs_raw[:, raw_s]
    return out
