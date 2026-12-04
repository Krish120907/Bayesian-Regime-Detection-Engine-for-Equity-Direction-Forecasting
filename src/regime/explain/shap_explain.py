"""Plain-language SHAP driver formatting for regime calls."""

from __future__ import annotations

import numpy as np

from regime import REGIME_NAMES


def format_regime_rationale(
    dominant_regime: int,
    feature_names: list[str],
    shap_values: np.ndarray,
    top_k: int = 5,
) -> tuple[str, list[str]]:
    """Build a plain-language rationale string and top-k driver bullets from SHAP values."""
    sv = np.asarray(shap_values, dtype=float)
    order = np.argsort(np.abs(sv))[::-1][:top_k]
    pos_parts: list[str] = []
    neg_parts: list[str] = []
    bullets: list[str] = []

    for idx in order:
        fname = feature_names[int(idx)]
        val = float(sv[int(idx)])
        bullets.append(f"{fname}: {val:+.4f}")
        if val >= 0.0:
            pos_parts.append(f"{fname} ({val:+.3f})")
        else:
            neg_parts.append(f"{fname} ({val:+.3f})")

    r_name = REGIME_NAMES[dominant_regime] if dominant_regime < len(REGIME_NAMES) else str(dominant_regime)
    pos_str = ", ".join(pos_parts[:3]) if pos_parts else "none"
    neg_str = ", ".join(neg_parts[:2]) if neg_parts else "none"
    sentence = f"{r_name} favoured mainly by {pos_str}; offset by {neg_str}."
    return sentence, bullets
