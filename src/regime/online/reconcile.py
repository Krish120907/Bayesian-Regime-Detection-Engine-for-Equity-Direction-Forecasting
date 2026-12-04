"""Online-vs-batch reconciliation gap (Total Variation Distance) and retrain trigger."""

from __future__ import annotations

import numpy as np


def total_variation_distance(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Compute per-day Total Variation Distance 0.5 * sum_k |p_k - q_k|."""
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    return 0.5 * np.sum(np.abs(p_arr - q_arr), axis=-1)


def compute_reconciliation_gap(
    online_probs: np.ndarray,
    batch_probs: np.ndarray,
    overlap_days: int = 20,
) -> float:
    """Mean Total Variation Distance between online and batch filtered probs on overlap window."""
    if len(online_probs) == 0 or len(batch_probs) == 0:
        return 0.0
    w = min(overlap_days, len(online_probs), len(batch_probs))
    tv = total_variation_distance(online_probs[-w:], batch_probs[-w:])
    return float(np.mean(tv))


def calibrate_retrain_threshold(
    historical_gaps: np.ndarray,
    quantile: float = 0.95,
    min_floor: float = 0.05,
) -> float:
    """Select retrain TVD threshold from empirical gap distribution on a calibration month."""
    if len(historical_gaps) == 0:
        return min_floor
    return float(max(min_floor, np.quantile(historical_gaps, quantile)))
