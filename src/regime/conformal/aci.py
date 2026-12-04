"""Adaptive Conformal Inference (ACI; Gibbs & Candes 2021) for distribution shift."""

from __future__ import annotations

from typing import Any

import numpy as np

from regime.conformal.split import lac_nonconformity_scores


def run_aci_online(
    probs: np.ndarray,
    y_true: np.ndarray,
    alpha_target: float = 0.10,
    gamma: float = 0.01,
    cal_window: int = 250,
) -> dict[str, Any]:
    """Run online Adaptive Conformal Inference over sequential probabilities.

    At step t (after initial ``cal_window`` warmup):
    - Compute finite-sample quantile at adaptive level ``1 - alpha_t`` on recent ``cal_window`` scores.
    - Construct prediction set C_t(x_t) and observe miscoverage ``err_t = 1{y_t not in C_t}``.
    - Update ``alpha_{t+1} = clip(alpha_t + gamma * (alpha_target - err_t), 0.001, 0.999)``.
    """
    p = np.asarray(probs, dtype=float)
    y = np.asarray(y_true, dtype=int)
    n, k = p.shape
    scores = lac_nonconformity_scores(p, y)

    sets: list[list[int]] = []
    convictions = np.zeros(n, dtype=float)
    alphas = np.full(n, alpha_target, dtype=float)
    covered = np.zeros(n, dtype=float)
    set_sizes = np.zeros(n, dtype=int)

    alpha_t = float(alpha_target)
    for t in range(n):
        alphas[t] = alpha_t
        if t < 20:
            # Tiny initial warmup: include top regimes up to 1-alpha_target
            q_t = 1.0 - alpha_target
        else:
            start = max(0, t - cal_window)
            hist_scores = scores[start:t]
            m = len(hist_scores)
            level = float(np.clip(np.ceil((m + 1) * (1.0 - alpha_t)) / m, 0.0, 1.0))
            q_t = float(np.quantile(hist_scores, level, method="higher"))

        thresh = 1.0 - q_t
        cset = [int(c) for c in range(k) if p[t, c] >= thresh]
        if not cset:
            cset = [int(np.argmax(p[t]))]
        sets.append(cset)
        set_sizes[t] = len(cset)
        convictions[t] = float(np.clip(1.0 - (len(cset) - 1) / max(1, k - 1), 0.0, 1.0))

        in_set = float(y[t] in cset)
        covered[t] = in_set
        err_t = 1.0 - in_set
        alpha_t = float(np.clip(alpha_t + gamma * (alpha_target - err_t), 0.001, 0.999))

    return {
        "sets": sets,
        "convictions": convictions,
        "alphas": alphas,
        "covered": covered,
        "set_sizes": set_sizes,
        "empirical_coverage": float(np.mean(covered[cal_window:])) if n > cal_window else float(np.mean(covered)),
        "mean_set_size": float(np.mean(set_sizes[cal_window:])) if n > cal_window else float(np.mean(set_sizes)),
    }
