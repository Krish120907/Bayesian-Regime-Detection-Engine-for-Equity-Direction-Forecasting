"""Vectorized Bootstrap Particle Filter with systematic resampling and Student-t option."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import gammaln


def systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """O(N) low-variance systematic resampling (zero Python loops over particles)."""
    n = len(weights)
    positions = (rng.random() + np.arange(n)) / n
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, positions, side="right").clip(0, n - 1)


def _emission_loglik_1d(
    y_t: float,
    mu: np.ndarray,
    sigma: np.ndarray,
    df: float | None = None,
) -> np.ndarray:
    if df is None:
        return -0.5 * np.log(2.0 * np.pi * (sigma ** 2)) - 0.5 * ((y_t - mu) / sigma) ** 2
    # Student-t emission log-density
    half_nu = 0.5 * df
    half_nu_1 = 0.5 * (df + 1.0)
    return (
        gammaln(half_nu_1)
        - gammaln(half_nu)
        - 0.5 * np.log(df * np.pi)
        - np.log(sigma)
        - half_nu_1 * np.log1p(((y_t - mu) / sigma) ** 2 / df)
    )


def run_particle_filter(
    y: np.ndarray,
    start_probs: np.ndarray,
    trans_probs: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    n_particles: int = 10000,
    df: float | None = None,
    ess_threshold_ratio: float = 0.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run vectorized Bootstrap Particle Filter over an observation sequence.

    Uses cumulative-sum vectorized categorical state propagation and systematic resampling.
    No Python loops over particles.
    """
    rng = np.random.default_rng(seed)
    y_arr = np.asarray(y, dtype=float)
    n_obs = len(y_arr)
    k = len(mu)

    cdf_start = np.cumsum(start_probs / np.sum(start_probs))
    cdf_start[-1] = 1.0
    cdf_trans = np.cumsum(trans_probs / np.sum(trans_probs, axis=1, keepdims=True), axis=1)
    cdf_trans[:, -1] = 1.0

    # Initialize particles from start_probs via vectorized inverse-CDF
    u0 = rng.random(n_particles)
    particles = np.searchsorted(cdf_start, u0, side="right").clip(0, k - 1)
    weights = np.full(n_particles, 1.0 / n_particles, dtype=float)

    filtered_probs = np.zeros((n_obs, k), dtype=float)
    ess_trace = np.zeros(n_obs, dtype=float)
    resamples = 0

    for t in range(n_obs):
        if t > 0:
            # Vectorized categorical transition per particle using cumulative probabilities
            row_cdfs = cdf_trans[particles]  # (P, K)
            u = rng.random((n_particles, 1))
            particles = np.sum(row_cdfs < u, axis=1).clip(0, k - 1)

        emit_lp = _emission_loglik_1d(float(y_arr[t]), mu[particles], sigma[particles], df=df)
        log_w = np.log(np.clip(weights, 1e-300, None)) + emit_lp
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        w_sum = np.sum(w)
        if w_sum <= 0.0 or not np.isfinite(w_sum):
            weights = np.full(n_particles, 1.0 / n_particles, dtype=float)
        else:
            weights = w / w_sum

        ess = float(1.0 / np.sum(weights ** 2))
        ess_trace[t] = ess

        # Posterior state probabilities at time t via vectorized bincount
        filtered_probs[t] = np.bincount(particles, weights=weights, minlength=k)

        if ess < ess_threshold_ratio * n_particles:
            idx = systematic_resample(weights, rng)
            particles = particles[idx]
            weights = np.full(n_particles, 1.0 / n_particles, dtype=float)
            resamples += 1

    return {
        "filtered_probs": filtered_probs,
        "ess_trace": ess_trace,
        "min_ess": float(np.min(ess_trace)) if n_obs else 0.0,
        "mean_ess": float(np.mean(ess_trace)) if n_obs else 0.0,
        "n_resamples": resamples,
    }
