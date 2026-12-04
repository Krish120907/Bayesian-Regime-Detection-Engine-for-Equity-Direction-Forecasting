"""RPS-based permutation feature importance on walk-forward test blocks."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from regime.evaluation.scoring import rps_score


def compute_rps_permutation_importance(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    n_repeats: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute increase in RPS when each feature column is randomly permuted."""
    rng = np.random.default_rng(seed)
    base_probs = predict_fn(X_test)
    base_rps = rps_score(y_test, base_probs)

    rows = []
    X_work = X_test.copy()
    for j, fname in enumerate(feature_names):
        deltas = []
        orig_col = X_work[:, j].copy()
        for _ in range(n_repeats):
            X_work[:, j] = rng.permutation(orig_col)
            perm_rps = rps_score(y_test, predict_fn(X_work))
            deltas.append(perm_rps - base_rps)
        X_work[:, j] = orig_col
        rows.append(
            {
                "feature": fname,
                "rps_importance_mean": float(np.mean(deltas)),
                "rps_importance_std": float(np.std(deltas)),
                "base_rps": base_rps,
            }
        )
    return pd.DataFrame(rows).sort_values("rps_importance_mean", ascending=False).reset_index(drop=True)
