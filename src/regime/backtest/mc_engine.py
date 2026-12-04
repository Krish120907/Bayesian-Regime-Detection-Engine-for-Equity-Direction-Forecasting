"""Regime-conditioned Monte Carlo engine with posterior-parameter uncertainty."""

from __future__ import annotations

from typing import Any

import numpy as np


def simulate_regime_mc_paths(
    current_probs: np.ndarray,
    trans_draws: np.ndarray,
    mu_draws: np.ndarray,
    sigma_draws: np.ndarray,
    n_paths: int = 10000,
    horizon_days: int = 252,
    risk_off_state: int = 0,
    dd_threshold: float = -0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate 252-day equity return paths drawing parameters from the Bayesian posterior.

    Parameters
    ----------
    current_probs : np.ndarray
        Current filtered regime probability vector ``(K,)``.
    trans_draws : np.ndarray
        Posterior transition matrices ``(S, K, K)``.
    mu_draws, sigma_draws : np.ndarray
        Posterior emission means and stds ``(S, K)``.
    """
    rng = np.random.default_rng(seed)
    n_draws, k = mu_draws.shape
    p0 = np.asarray(current_probs, dtype=float)
    p0 = p0 / np.sum(p0)

    # Sample posterior parameter index per path (propagates parameter uncertainty)
    param_idx = rng.integers(0, n_draws, size=n_paths)
    trans_p = trans_draws[param_idx]  # (P, K, K)
    mu_p = mu_draws[param_idx]        # (P, K)
    sig_p = sigma_draws[param_idx]    # (P, K)

    # Initial regime draw
    cdf0 = np.cumsum(p0)
    cdf0[-1] = 1.0
    states = np.searchsorted(cdf0, rng.random(n_paths), side="right").clip(0, k - 1)

    log_rets = np.zeros((n_paths, horizon_days), dtype=float)
    visited_risk_off_90 = np.zeros(n_paths, dtype=bool)
    idx_paths = np.arange(n_paths)

    for t in range(horizon_days):
        if t > 0:
            row_probs = trans_p[idx_paths, states]  # (P, K)
            row_cdfs = np.cumsum(row_probs, axis=1)
            row_cdfs[:, -1] = 1.0
            u = rng.random((n_paths, 1))
            states = np.sum(row_cdfs < u, axis=1).clip(0, k - 1)
        if t < 90:
            visited_risk_off_90 |= (states == risk_off_state)
        m_t = mu_p[idx_paths, states]
        s_t = sig_p[idx_paths, states]
        log_rets[:, t] = rng.normal(m_t, s_t)

    cum_ret = np.exp(np.cumsum(log_rets, axis=1)) - 1.0  # (P, H)
    # Pathwise max drawdown
    wealth = np.hstack([np.ones((n_paths, 1)), 1.0 + cum_ret])
    peaks = np.maximum.accumulate(wealth, axis=1)
    drawdowns = wealth / peaks - 1.0
    max_dd = np.min(drawdowns, axis=1)

    final_ret = cum_ret[:, -1]
    var_95 = float(np.quantile(final_ret, 0.05))
    tail = final_ret[final_ret <= var_95]
    cvar_95 = float(np.mean(tail)) if len(tail) else var_95

    p_risk_off_90 = float(np.mean(visited_risk_off_90))
    if np.any(visited_risk_off_90):
        cond_dd_95 = float(np.quantile(max_dd[visited_risk_off_90], 0.05))
    else:
        cond_dd_95 = float(np.quantile(max_dd, 0.05))

    pcts = {
        "p05": np.quantile(cum_ret, 0.05, axis=0),
        "p25": np.quantile(cum_ret, 0.25, axis=0),
        "p50": np.quantile(cum_ret, 0.50, axis=0),
        "p75": np.quantile(cum_ret, 0.75, axis=0),
        "p95": np.quantile(cum_ret, 0.95, axis=0),
    }

    cond_stmt = (
        f"If transition to Risk-Off occurs within 90 days (prob={p_risk_off_90:.1%}), "
        f"5th-percentile worst-case drawdown deepens to {cond_dd_95:.1%}."
    )

    return {
        "percentiles": pcts,
        "final_returns": final_ret,
        "max_drawdowns": max_dd,
        "var_95": var_95,
        "cvar_95": cvar_95,
        "p_negative_1y": float(np.mean(final_ret < 0.0)),
        "p_dd_worse_thresh": float(np.mean(max_dd < dd_threshold)),
        "p_risk_off_90d": p_risk_off_90,
        "conditional_risk_off_dd95": cond_dd_95,
        "conditional_statement": cond_stmt,
    }
