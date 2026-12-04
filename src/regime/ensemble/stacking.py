"""Time-respecting simplex-constrained OOF stacking (with volatility-bucket variant)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from regime.evaluation.scoring import rps_score


def fit_simplex_weights(
    member_probs: np.ndarray,
    y_true: np.ndarray,
    objective: str = "rps",
    l2_reg: float = 1e-3,
) -> np.ndarray:
    """Fit convex simplex weights w >= 0, sum(w) = 1 minimizing OOF RPS or log-loss."""
    m, n, k = member_probs.shape
    w0 = np.full(m, 1.0 / m, dtype=float)

    def loss_fn(w: np.ndarray) -> float:
        p = np.einsum("m,mnk->nk", w, member_probs)
        p = np.clip(p, 1e-12, 1.0)
        p = p / p.sum(axis=1, keepdims=True)
        if objective == "logloss":
            val = float(-np.mean(np.log(p[np.arange(n), y_true])))
        else:
            val = rps_score(y_true, p)
        reg = l2_reg * float(np.sum((w - w0) ** 2))
        return val + reg

    bounds = [(0.0, 1.0) for _ in range(m)]
    cons = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}
    res = minimize(loss_fn, w0, method="SLSQP", bounds=bounds, constraints=cons)
    w_opt = np.clip(res.x, 0.0, 1.0)
    return w_opt / np.sum(w_opt)


def expanding_stacking(
    member_probs: np.ndarray,
    y_true: np.ndarray,
    min_history: int = 252,
    refit_step: int = 63,
    objective: str = "rps",
) -> tuple[np.ndarray, np.ndarray]:
    """Causal expanding-window simplex stacking re-estimated every ``refit_step`` days."""
    m, n, k = member_probs.shape
    weights = np.zeros((n, m), dtype=float)
    combined = np.zeros((n, k), dtype=float)

    cur_w = np.full(m, 1.0 / m, dtype=float)
    for t in range(n):
        if t >= min_history and (t - min_history) % refit_step == 0:
            cur_w = fit_simplex_weights(member_probs[:, :t, :], y_true[:t], objective=objective)
        weights[t] = cur_w
        combined[t] = np.einsum("m,mk->k", cur_w, member_probs[:, t, :])
        combined[t] /= np.sum(combined[t])

    return weights, combined
