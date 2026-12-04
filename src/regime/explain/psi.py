"""Population Stability Index (PSI) for feature distribution drift monitoring."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Compute Population Stability Index between reference (train) and current (live) arrays."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) < 20 or len(act) < 10:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(exp, quantiles)
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    exp_pct = np.clip(exp_counts / max(1, len(exp)), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(1, len(act)), 1e-4, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_feature_psi_table(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    alarm_threshold: float = 0.25,
) -> pd.DataFrame:
    """Compute PSI per feature column and flag features exceeding ``alarm_threshold``."""
    rows = []
    for col in train_df.columns:
        if col not in eval_df.columns:
            continue
        psi_val = compute_psi(train_df[col].to_numpy(), eval_df[col].to_numpy())
        rows.append(
            {
                "feature": col,
                "psi": psi_val,
                "alarm": bool(psi_val > alarm_threshold),
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
