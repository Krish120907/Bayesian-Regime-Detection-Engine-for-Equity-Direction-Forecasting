"""Causal skill baselines (climatology and persistence) and skill scores."""

from __future__ import annotations

import numpy as np


def climatology_probs(
    y_train: np.ndarray,
    n_eval: int,
    n_classes: int = 5,
    laplace_alpha: float = 1.0,
) -> np.ndarray:
    """Expanding-window base-rate probabilities computed strictly from training labels."""
    counts = np.bincount(np.asarray(y_train, dtype=int), minlength=n_classes).astype(float)
    rates = (counts + laplace_alpha) / (counts.sum() + n_classes * laplace_alpha)
    return np.tile(rates, (n_eval, 1))


def persistence_probs(
    y_past: np.ndarray,
    eps: float = 0.01,
    n_classes: int = 5,
    init_probs: np.ndarray | None = None,
) -> np.ndarray:
    """Causal persistence baseline: day t forecast uses decoded regime at t-1 (smoothed by eps).

    Parameters
    ----------
    y_past : np.ndarray
        Array of length N where entry t-1 is the realised regime at t-1.
        Entry 0 receives ``init_probs`` (uniform if None), never using y_0 to predict day 0.
    """
    y = np.asarray(y_past, dtype=int)
    n = len(y)
    probs = np.full((n, n_classes), eps / n_classes, dtype=float)
    if n == 0:
        return probs

    if init_probs is not None:
        probs[0] = np.asarray(init_probs, dtype=float)
    else:
        probs[0] = np.full(n_classes, 1.0 / n_classes, dtype=float)

    for t in range(1, n):
        probs[t, y[t - 1]] += 1.0 - eps
    return probs


def skill_score(score_model: float, score_ref: float) -> float:
    """Skill score = 1 - score_model / score_ref (for negatively-oriented proper scores)."""
    if score_ref <= 1e-12:
        return 0.0
    return float(1.0 - score_model / score_ref)
