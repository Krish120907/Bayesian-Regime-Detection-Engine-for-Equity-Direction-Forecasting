"""Conformal coverage diagnostics, post-hoc temperature scaling, and rolling curves."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from regime.evaluation.scoring import ece_score, log_loss_score


def fit_temperature_scaler(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Fit positive temperature T > 0 minimizing calibration log-loss."""
    p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    log_p = np.log(p)
    y = np.asarray(y_true, dtype=int)

    def obj(T: float) -> float:
        scaled = softmax(log_p / T, axis=1)
        return log_loss_score(y, scaled)

    res = minimize_scalar(obj, bounds=(0.25, 5.0), method="bounded")
    return float(res.x)


def apply_temperature_scaling(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply fitted temperature T to probability matrix."""
    p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    return softmax(np.log(p) / temperature, axis=1)


def evaluate_conformal_sets(
    sets: list[list[int]],
    y_true: np.ndarray,
    n_classes: int = 5,
) -> dict[str, Any]:
    """Compute overall coverage, average set size, and per-regime coverage."""
    y = np.asarray(y_true, dtype=int)
    cov = np.array([float(y[i] in sets[i]) for i in range(len(y))])
    sizes = np.array([len(s) for s in sets], dtype=float)
    per_class = {}
    for c in range(n_classes):
        mask = y == c
        if np.sum(mask) > 0:
            per_class[c] = {"count": int(np.sum(mask)), "coverage": float(np.mean(cov[mask]))}
        else:
            per_class[c] = {"count": 0, "coverage": np.nan}
    return {
        "coverage": float(np.mean(cov)),
        "avg_set_size": float(np.mean(sizes)),
        "per_class": per_class,
        "covered_vec": cov,
        "size_vec": sizes,
    }


def rolling_coverage_series(
    covered_vec: np.ndarray,
    index: pd.DatetimeIndex,
    window: int = 252,
) -> pd.Series:
    """Compute rolling 252-day empirical coverage curve."""
    return pd.Series(covered_vec, index=index).rolling(window, min_periods=30).mean()
