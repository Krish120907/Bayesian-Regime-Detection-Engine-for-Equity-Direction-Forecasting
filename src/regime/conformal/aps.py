"""Adaptive Prediction Sets (APS) conformal classification (randomized and non-randomized)."""

from __future__ import annotations

import numpy as np


def aps_nonconformity_scores(
    probs: np.ndarray,
    y_true: np.ndarray,
    randomized: bool = False,
    seed: int = 42,
) -> np.ndarray:
    """Compute APS cumulative sorted probability scores up to the true class."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(y_true, dtype=int)
    n, k = p.shape
    rng = np.random.default_rng(seed)
    scores = np.zeros(n, dtype=float)

    for i in range(n):
        order = np.argsort(-p[i], kind="mergesort")
        sorted_p = p[i, order]
        cumsum = np.cumsum(sorted_p)
        pos = int(np.where(order == y[i])[0][0])
        if randomized:
            u = rng.random()
            prev = cumsum[pos - 1] if pos > 0 else 0.0
            scores[i] = prev + u * sorted_p[pos]
        else:
            scores[i] = cumsum[pos]
    return scores


def fit_aps_threshold(
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
    alpha: float = 0.10,
    randomized: bool = False,
    seed: int = 42,
) -> float:
    """Fit finite-sample APS threshold on contiguous calibration block."""
    scores = aps_nonconformity_scores(cal_probs, cal_y, randomized=randomized, seed=seed)
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def predict_aps_sets(
    probs: np.ndarray,
    q_hat: float,
    randomized: bool = False,
    seed: int = 42,
) -> tuple[list[list[int]], np.ndarray]:
    """Construct APS prediction sets and conviction scores."""
    p = np.asarray(probs, dtype=float)
    n, k = p.shape
    rng = np.random.default_rng(seed)
    sets: list[list[int]] = []
    convictions = np.zeros(n, dtype=float)

    for i in range(n):
        order = np.argsort(-p[i], kind="mergesort")
        sorted_p = p[i, order]
        cumsum = np.cumsum(sorted_p)
        chosen: list[int] = []
        for idx_pos, cls in enumerate(order):
            prev = cumsum[idx_pos - 1] if idx_pos > 0 else 0.0
            if randomized:
                u = rng.random()
                if prev + u * sorted_p[idx_pos] <= q_hat:
                    chosen.append(int(cls))
                else:
                    if not chosen:
                        chosen.append(int(cls))
                    break
            else:
                chosen.append(int(cls))
                if cumsum[idx_pos] >= q_hat:
                    break
        if not chosen:
            chosen = [int(order[0])]
        sets.append(sorted(chosen))
        convictions[i] = float(np.clip(1.0 - (len(chosen) - 1) / max(1, k - 1), 0.0, 1.0))

    return sets, convictions
