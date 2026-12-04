"""Split conformal prediction (LAC score) with finite-sample quantile and conviction score."""

from __future__ import annotations

import numpy as np


def lac_nonconformity_scores(probs: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Compute Least Ambiguous Set-valued Classifier (LAC) scores: 1 - p_{y_true}."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(y_true, dtype=int)
    return 1.0 - p[np.arange(len(y)), y]


def fit_split_conformal_threshold(
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Fit finite-sample split-conformal quantile q_hat on contiguous calibration block."""
    scores = lac_nonconformity_scores(cal_probs, cal_y)
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    # Use method='higher' (not deprecated interpolation='higher') per AGENT_GUIDE Sec 4
    return float(np.quantile(scores, level, method="higher"))


def predict_conformal_sets(
    probs: np.ndarray,
    q_hat: float,
) -> tuple[list[list[int]], np.ndarray]:
    """Construct prediction sets C(x) = {k : 1 - p_k <= q_hat} and conviction scores."""
    p = np.asarray(probs, dtype=float)
    n, k = p.shape
    threshold = 1.0 - q_hat
    sets: list[list[int]] = []
    convictions = np.zeros(n, dtype=float)

    for i in range(n):
        cset = [int(c) for c in range(k) if p[i, c] >= threshold]
        if not cset:
            cset = [int(np.argmax(p[i]))]
        sets.append(cset)
        convictions[i] = float(np.clip(1.0 - (len(cset) - 1) / max(1, k - 1), 0.0, 1.0))

    return sets, convictions
