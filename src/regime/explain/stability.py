"""Regime flip-rate stability monitoring and composite retraining trigger."""

from __future__ import annotations

from typing import Any

import numpy as np


def dominant_regime_flip_rate(probs: np.ndarray) -> float:
    """Compute day-to-day dominant-regime flip rate over a probability sequence."""
    if len(probs) < 2:
        return 0.0
    dom = np.argmax(probs, axis=1)
    return float(np.mean(dom[1:] != dom[:-1]))


def retraining_trigger(
    coverage_recent: float,
    target_coverage: float = 0.90,
    coverage_tol: float = 0.05,
    psi_max: float = 0.0,
    psi_threshold: float = 0.25,
    recon_gap: float = 0.0,
    recon_threshold: float = 0.10,
    bocpd_p_recent: float = 0.0,
    bocpd_threshold: float = 0.50,
) -> dict[str, Any]:
    """Evaluate composite governance retraining trigger across 4 health signals."""
    reasons: list[str] = []
    if coverage_recent < (target_coverage - coverage_tol):
        reasons.append(f"coverage_shortfall ({coverage_recent:.3f} < {target_coverage - coverage_tol:.3f})")
    if psi_max > psi_threshold:
        reasons.append(f"feature_drift_psi ({psi_max:.3f} > {psi_threshold})")
    if recon_gap > recon_threshold:
        reasons.append(f"online_batch_gap ({recon_gap:.3f} > {recon_threshold})")
    if bocpd_p_recent > bocpd_threshold:
        reasons.append(f"bocpd_changepoint ({bocpd_p_recent:.3f} > {bocpd_threshold})")
    return {
        "retrain_recommended": len(reasons) > 0,
        "reasons": reasons,
        "n_flags": len(reasons),
    }
