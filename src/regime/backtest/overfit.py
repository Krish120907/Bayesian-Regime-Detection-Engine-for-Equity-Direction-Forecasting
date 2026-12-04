"""Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) and CSCV PBO."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

EULER_GAMMA = 0.5772156649015329


def deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int,
    trial_sharpe_std: float | None = None,
    annual_factor: float = 252.0,
) -> dict[str, float]:
    """Compute Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR).

    Uses actual ``n_trials`` (e.g., from ``experiment_log.csv``) and non-normality
    (skewness and excess kurtosis) of the strategy return series.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    t_len = len(r)
    if t_len < 10:
        return {"sr_annual": 0.0, "sr_daily": 0.0, "sr_bench_daily": 0.0, "dsr": 0.5}

    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    sr_daily = mu / sd if sd > 1e-12 else 0.0
    sr_annual = sr_daily * np.sqrt(annual_factor)

    sk = float(skew(r))
    kt = float(kurtosis(r, fisher=False))  # Pearson kurtosis (Normal = 3)

    n_tr = max(1, int(n_trials))
    if trial_sharpe_std is None:
        # Expected variance across independent trials on daily scale
        v_sr = (1.0 / t_len)
    else:
        v_sr = (trial_sharpe_std / np.sqrt(annual_factor)) ** 2

    if n_tr == 1:
        sr_bench = 0.0
    else:
        z1 = norm.ppf(1.0 - 1.0 / n_tr)
        z2 = norm.ppf(1.0 - 1.0 / (n_tr * np.e))
        sr_bench = np.sqrt(v_sr) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)

    denom_inner = max(1e-12, 1.0 - sk * sr_daily + ((kt - 1.0) / 4.0) * (sr_daily ** 2))
    z_stat = (sr_daily - sr_bench) * np.sqrt(t_len - 1.0) / np.sqrt(denom_inner)
    dsr = float(norm.cdf(z_stat))

    return {
        "sr_annual": float(sr_annual),
        "sr_daily": float(sr_daily),
        "sr_bench_daily": float(sr_bench),
        "dsr": dsr,
        "n_trials": float(n_tr),
    }


def count_logged_trials(exp_log_path: Path) -> tuple[int, float | None]:
    """Count total logged trials and std of logged Sharpes from ``experiment_log.csv``."""
    if not exp_log_path.exists():
        return 1, None
    df = pd.read_csv(exp_log_path)
    n_trials = max(1, len(df))
    sharpes = pd.to_numeric(df.get("sharpe", pd.Series(dtype=float)), errors="coerce").dropna()
    sd = float(sharpes.std(ddof=1)) if len(sharpes) >= 3 and sharpes.std(ddof=1) > 1e-6 else None
    return n_trials, sd


def compute_pbo_cscv(
    strategy_returns_matrix: np.ndarray,
    n_partitions: int = 16,
) -> float:
    """Compute Probability of Backtest Overfitting (PBO) via Combinatorially Symmetric CV.

    Parameters
    ----------
    strategy_returns_matrix : np.ndarray
        Shape ``(T, M)`` where M is the number of evaluated overlay configurations.
    n_partitions : int
        Even number of contiguous time blocks S (default 16).
    """
    R = np.asarray(strategy_returns_matrix, dtype=float)
    t_len, m = R.shape
    if m < 2 or t_len < n_partitions * 5:
        return 0.0

    # Split into S equal contiguous blocks
    block_size = t_len // n_partitions
    blocks = [R[i * block_size : (i + 1) * block_size] for i in range(n_partitions)]
    half = n_partitions // 2

    logits = []
    # Cap combinations at 500 if C(16,8)=12870 for fast deterministic evaluation
    all_combos = list(itertools.combinations(range(n_partitions), half))
    if len(all_combos) > 500:
        step = len(all_combos) // 500
        all_combos = all_combos[::step][:500]

    for is_idx in all_combos:
        oos_idx = [j for j in range(n_partitions) if j not in is_idx]
        R_is = np.vstack([blocks[i] for i in is_idx])
        R_oos = np.vstack([blocks[i] for i in oos_idx])

        sr_is = np.mean(R_is, axis=0) / np.maximum(np.std(R_is, axis=0, ddof=1), 1e-12)
        sr_oos = np.mean(R_oos, axis=0) / np.maximum(np.std(R_oos, axis=0, ddof=1), 1e-12)

        best_is = int(np.argmax(sr_is))
        rank_oos = float(np.sum(sr_oos <= sr_oos[best_is])) / float(m + 1)
        rank_oos = float(np.clip(rank_oos, 1e-4, 1.0 - 1e-4))
        logits.append(np.log(rank_oos / (1.0 - rank_oos)))

    return float(np.mean(np.array(logits) <= 0.0))
