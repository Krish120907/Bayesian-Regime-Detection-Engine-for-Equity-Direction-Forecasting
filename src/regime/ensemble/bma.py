"""Causal Dynamic Bayesian Model Averaging (BMA) over out-of-fold predictive log-likelihoods."""

from __future__ import annotations

import numpy as np


def compute_dynamic_bma_weights(
    member_probs: np.ndarray,
    y_true: np.ndarray,
    halflife_days: float = 126.0,
    temperature: float = 1.0,
    min_weight: float = 0.03,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal dynamic BMA weights (M, N -> N, M) and combined probs (N, K).

    Weights at day ``t`` depend ONLY on predictive log-likelihoods up to ``t-1``.
    """
    m, n, k = member_probs.shape
    decay = float(np.exp(-np.log(2.0) / max(1.0, halflife_days)))
    weights = np.zeros((n, m), dtype=float)
    combined = np.zeros((n, k), dtype=float)

    cum_ll = np.zeros(m, dtype=float)
    for t in range(n):
        if t == 0:
            w_t = np.full(m, 1.0 / m, dtype=float)
        else:
            logits = (cum_ll / max(1e-6, temperature))
            logits -= np.max(logits)
            raw_w = np.exp(logits)
            raw_w /= np.sum(raw_w)
            # Apply floor weight and renormalize onto simplex
            w_t = (1.0 - m * min_weight) * raw_w + min_weight
            w_t = np.clip(w_t, min_weight, 1.0)
            w_t /= np.sum(w_t)

        weights[t] = w_t
        combined[t] = np.einsum("m,mk->k", w_t, member_probs[:, t, :])
        combined[t] /= np.sum(combined[t])

        # Update cumulative exponentially weighted log-likelihood AFTER predicting day t
        ll_t = np.log(np.clip(member_probs[:, t, y_true[t]], 1e-12, 1.0))
        cum_ll = decay * cum_ll + ll_t

    return weights, combined
