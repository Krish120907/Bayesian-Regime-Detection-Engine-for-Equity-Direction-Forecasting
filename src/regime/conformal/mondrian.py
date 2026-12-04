"""Mondrian (class-conditional) conformal prediction for per-regime coverage guarantees."""

from __future__ import annotations

import numpy as np

from regime.conformal.split import lac_nonconformity_scores


def fit_mondrian_thresholds(
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
    alpha: float = 0.10,
    min_class_count: int = 10,
) -> dict[int, float]:
    """Fit per-class LAC quantiles on calibration block, falling back to global quantile for rare classes."""
    p = np.asarray(cal_probs, dtype=float)
    y = np.asarray(cal_y, dtype=int)
    k = p.shape[1]
    scores = lac_nonconformity_scores(p, y)

    global_level = min(1.0, np.ceil((len(scores) + 1) * (1.0 - alpha)) / max(1, len(scores)))
    global_q = float(np.quantile(scores, global_level, method="higher"))

    thresholds: dict[int, float] = {}
    for c in range(k):
        cls_scores = scores[y == c]
        if len(cls_scores) < min_class_count:
            thresholds[c] = global_q
        else:
            m = len(cls_scores)
            lvl = min(1.0, np.ceil((m + 1) * (1.0 - alpha)) / m)
            thresholds[c] = float(np.quantile(cls_scores, lvl, method="higher"))
    return thresholds


def predict_mondrian_sets(
    probs: np.ndarray,
    thresholds: dict[int, float],
) -> tuple[list[list[int]], np.ndarray]:
    """Construct class-conditional Mondrian prediction sets C(x) = {c : 1 - p_c <= q_c}."""
    p = np.asarray(probs, dtype=float)
    n, k = p.shape
    sets: list[list[int]] = []
    convictions = np.zeros(n, dtype=float)

    for i in range(n):
        cset = [int(c) for c in range(k) if (1.0 - p[i, c]) <= thresholds.get(c, 1.0)]
        if not cset:
            cset = [int(np.argmax(p[i]))]
        sets.append(cset)
        convictions[i] = float(np.clip(1.0 - (len(cset) - 1) / max(1, k - 1), 0.0, 1.0))
    return sets, convictions
