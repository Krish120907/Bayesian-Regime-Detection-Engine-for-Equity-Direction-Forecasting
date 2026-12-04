"""Dirichlet-multinomial streaming transition matrix updates from soft filtered probabilities."""

from __future__ import annotations

import numpy as np


class StreamingTransitionUpdater:
    """Conjugate Dirichlet streaming updater for regime transition counts."""

    def __init__(
        self,
        n_states: int = 5,
        prior_diag: float = 10.0,
        prior_off_diag: float = 1.0,
        forgetting_factor: float = 0.995,
    ) -> None:
        self.n_states = int(n_states)
        self.forgetting_factor = float(forgetting_factor)
        self.alpha0 = np.full((n_states, n_states), prior_off_diag, dtype=float)
        np.fill_diagonal(self.alpha0, prior_diag)
        self.counts = np.zeros((n_states, n_states), dtype=float)
        self.prev_probs: np.ndarray | None = None

    def update(self, filtered_probs_t: np.ndarray) -> np.ndarray:
        """Update soft transition counts with day-t filtered regime probabilities."""
        p_t = np.asarray(filtered_probs_t, dtype=float)
        p_t = p_t / max(float(p_t.sum()), 1e-12)
        if self.prev_probs is not None:
            soft_pair = np.outer(self.prev_probs, p_t)
            self.counts = self.forgetting_factor * self.counts + soft_pair
        self.prev_probs = p_t
        return self.posterior_transmat()

    def posterior_transmat(self) -> np.ndarray:
        """Return posterior mean transition matrix (row-normalized)."""
        alpha_post = self.alpha0 + self.counts
        return alpha_post / alpha_post.sum(axis=1, keepdims=True)
