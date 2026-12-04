"""Proper scoring rules and calibration metrics for ordinal 5-regime forecasting."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import log_loss as sk_log_loss


def _validate_inputs(y_true: np.ndarray, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    if p.ndim != 2:
        raise ValueError(f"probs must be 2D (N, K), got shape {p.shape}")
    if len(y) != len(p):
        raise ValueError(f"Length mismatch: y_true={len(y)}, probs={len(p)}")
    row_sums = np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)
    p = np.clip(p / row_sums, 0.0, 1.0)
    return y, p


def rps_per_sample(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Compute ordinal Ranked Probability Score (normalized by K-1) per observation."""
    y, p = _validate_inputs(y_true, probs)
    n, k = p.shape
    y_onehot = np.zeros((n, k), dtype=float)
    y_onehot[np.arange(n), y] = 1.0
    cdf_p = np.cumsum(p, axis=1)[:, :-1]
    cdf_y = np.cumsum(y_onehot, axis=1)[:, :-1]
    return np.sum((cdf_p - cdf_y) ** 2, axis=1) / max(1, k - 1)


def rps_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Mean ordinal Ranked Probability Score (normalized by K-1; lower is better)."""
    return float(np.mean(rps_per_sample(y_true, probs)))


def log_loss_score(y_true: np.ndarray, probs: np.ndarray, eps: float = 1e-15) -> float:
    """Multi-class log loss matching scikit-learn."""
    y, p = _validate_inputs(y_true, probs)
    k = p.shape[1]
    p_clip = np.clip(p, eps, 1.0 - eps)
    p_clip = p_clip / p_clip.sum(axis=1, keepdims=True)
    return float(sk_log_loss(y, p_clip, labels=list(range(k))))


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Multi-class Brier score: mean over samples of sum_k (p_ik - y_ik)^2."""
    y, p = _validate_inputs(y_true, probs)
    n, k = p.shape
    y_onehot = np.zeros((n, k), dtype=float)
    y_onehot[np.arange(n), y] = 1.0
    return float(np.mean(np.sum((p - y_onehot) ** 2, axis=1)))


def ece_score(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
    adaptive: bool = False,
) -> float:
    """Top-label Expected Calibration Error (equal-width or equal-mass adaptive bins)."""
    y, p = _validate_inputs(y_true, probs)
    conf = np.max(p, axis=1)
    pred = np.argmax(p, axis=1)
    acc = (pred == y).astype(float)
    n = len(y)
    if n == 0:
        return 0.0

    if adaptive:
        edges = np.quantile(conf, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0] = -1e-9
        edges[-1] = 1.0 + 1e-9
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        edges[0] = -1e-9
        edges[-1] = 1.0 + 1e-9

    ece = 0.0
    for i in range(n_bins):
        mask = (conf > edges[i]) & (conf <= edges[i + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def murphy_decomposition(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> dict[int, dict[str, float]]:
    """Per-regime one-vs-rest Murphy Brier decomposition (UNC, REL, RES, Brier)."""
    y, p = _validate_inputs(y_true, probs)
    k = p.shape[1]
    n = len(y)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    edges[0] = -1e-9
    edges[-1] = 1.0 + 1e-9

    out: dict[int, dict[str, float]] = {}
    for c in range(k):
        yc = (y == c).astype(float)
        pc = p[:, c]
        y_bar = float(np.mean(yc))
        unc = y_bar * (1.0 - y_bar)
        rel = 0.0
        res = 0.0
        for b in range(n_bins):
            mask = (pc > edges[b]) & (pc <= edges[b + 1])
            nk = int(np.sum(mask))
            if nk > 0:
                pk_bar = float(np.mean(pc[mask]))
                yk_bar = float(np.mean(yc[mask]))
                rel += (nk / n) * ((pk_bar - yk_bar) ** 2)
                res += (nk / n) * ((yk_bar - y_bar) ** 2)
        brier_c = float(np.mean((pc - yc) ** 2))
        out[c] = {"unc": unc, "rel": rel, "res": res, "brier": brier_c}
    return out
