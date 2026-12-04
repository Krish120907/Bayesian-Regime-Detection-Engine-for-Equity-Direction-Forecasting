"""Adams-MacKay Bayesian Online Changepoint Detection with exact Student-t predictive."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import gammaln


def _student_t_logpdf(x: np.ndarray, df: np.ndarray, loc: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Vectorized exact Student-t log-PDF across run lengths (and optional feature dims)."""
    half_nu = 0.5 * df
    half_nu_1 = 0.5 * (df + 1.0)
    return (
        gammaln(half_nu_1)
        - gammaln(half_nu)
        - 0.5 * np.log(df * np.pi)
        - np.log(scale)
        - half_nu_1 * np.log1p(((x - loc) / scale) ** 2 / df)
    )


class OnlineBOCPD:
    """Vectorized Adams-MacKay BOCPD with Normal-Gamma conjugate prior and Student-t predictive.

    Truncates run-length support at ``max_run_length`` for O(R) per-step online updates.
    Supports 1D or D-dimensional conditionally independent features.
    """

    def __init__(
        self,
        hazard: float = 1.0 / 200.0,
        max_run_length: int = 300,
        mu0: float = 0.0,
        kappa0: float = 0.1,
        alpha0: float = 1.0,
        beta0: float = 1.0,
        n_dims: int = 1,
    ) -> None:
        self.hazard = float(hazard)
        self.max_run_length = int(max_run_length)
        self.mu0 = float(mu0)
        self.kappa0 = float(kappa0)
        self.alpha0 = float(alpha0)
        self.beta0 = float(beta0)
        self.n_dims = int(n_dims)
        self.reset()

    def reset(self) -> None:
        r = self.max_run_length + 1
        d = self.n_dims
        self.run_probs = np.zeros(r, dtype=float)
        self.run_probs[0] = 1.0
        self.active_len = 1

        self.mu = np.full((r, d), self.mu0, dtype=float)
        self.kappa = np.full((r, d), self.kappa0, dtype=float)
        self.alpha = np.full((r, d), self.alpha0, dtype=float)
        self.beta = np.full((r, d), self.beta0, dtype=float)

    def update(self, x_t: np.ndarray | float, alarm_run_window: int = 5) -> dict[str, Any]:
        """Consume one observation (scalar or 1D vector) and return changepoint probabilities."""
        x = np.atleast_1d(np.asarray(x_t, dtype=float))
        if len(x) != self.n_dims:
            raise ValueError(f"Expected {self.n_dims} dims, got {len(x)}")

        m = self.active_len
        mu_m = self.mu[:m]
        kappa_m = self.kappa[:m]
        alpha_m = self.alpha[:m]
        beta_m = self.beta[:m]

        # Exact Student-t predictive parameters for Normal-Gamma conjugate prior
        df = 2.0 * alpha_m
        scale = np.sqrt(beta_m * (kappa_m + 1.0) / (alpha_m * kappa_m))
        log_pred_dims = _student_t_logpdf(x[None, :], df, mu_m, scale)
        log_pred = np.sum(log_pred_dims, axis=1)  # (m,)

        # Shift log_pred for numerical stability
        log_pred -= np.max(log_pred)
        pred_probs = np.exp(log_pred)

        r_cur = self.run_probs[:m]
        growth = r_cur * pred_probs * (1.0 - self.hazard)
        cp_mass = float(np.sum(r_cur * pred_probs * self.hazard))

        next_m = min(m + 1, self.max_run_length + 1)
        new_probs = np.zeros(self.max_run_length + 1, dtype=float)
        new_probs[0] = cp_mass
        if next_m > 1:
            new_probs[1:next_m] = growth[: next_m - 1]
        tot = np.sum(new_probs[:next_m])
        if tot <= 0.0 or not np.isfinite(tot):
            new_probs[0] = 1.0
        else:
            new_probs[:next_m] /= tot
        self.run_probs = new_probs
        self.active_len = next_m

        # Conjugate Normal-Gamma parameter update shifted to new run lengths
        k_new = kappa_m + 1.0
        mu_new = (kappa_m * mu_m + x[None, :]) / k_new
        alpha_new = alpha_m + 0.5
        beta_new = beta_m + (kappa_m * ((x[None, :] - mu_m) ** 2)) / (2.0 * k_new)

        shift_n = next_m - 1
        if shift_n > 0:
            self.mu[1:next_m] = mu_new[:shift_n]
            self.kappa[1:next_m] = k_new[:shift_n]
            self.alpha[1:next_m] = alpha_new[:shift_n]
            self.beta[1:next_m] = beta_new[:shift_n]
        self.mu[0] = self.mu0
        self.kappa[0] = self.kappa0
        self.alpha[0] = self.alpha0
        self.beta[0] = self.beta0

        p_recent_cp = float(np.sum(self.run_probs[: min(alarm_run_window + 1, next_m)]))
        map_rl = int(np.argmax(self.run_probs[:next_m]))
        expected_rl = float(np.sum(np.arange(next_m) * self.run_probs[:next_m]))
        return {
            "p_changepoint": float(self.run_probs[0]),
            "p_recent_cp": p_recent_cp,
            "map_run_length": map_rl,
            "expected_run_length": expected_rl,
        }


def run_bocpd_sequence(
    X: np.ndarray,
    hazard: float = 1.0 / 200.0,
    max_run_length: int = 300,
    alarm_run_window: int = 5,
) -> dict[str, np.ndarray]:
    """Run BOCPD sequentially over an array of shape ``(N,)`` or ``(N, D)``."""
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    n, d = arr.shape
    det = OnlineBOCPD(hazard=hazard, max_run_length=max_run_length, n_dims=d)

    p_cp = np.zeros(n, dtype=float)
    p_recent = np.zeros(n, dtype=float)
    map_rl = np.zeros(n, dtype=int)
    exp_rl = np.zeros(n, dtype=float)

    for t in range(n):
        res = det.update(arr[t], alarm_run_window=alarm_run_window)
        p_cp[t] = res["p_changepoint"]
        p_recent[t] = res["p_recent_cp"]
        map_rl[t] = res["map_run_length"]
        exp_rl[t] = res["expected_run_length"]

    return {
        "p_changepoint": p_cp,
        "p_recent_cp": p_recent,
        "map_run_length": map_rl,
        "expected_run_length": exp_rl,
    }
