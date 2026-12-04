"""Statsmodels Markov-Switching Regression (3 regimes, switching variance)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from regime.utils.logging import get_logger

logger = get_logger(__name__)


def fit_markov_regression(
    returns: pd.Series,
    k_regimes: int = 3,
    switching_variance: bool = True,
) -> dict[str, Any]:
    """Fit 3-regime statsmodels MarkovRegression on equity returns and order regimes by mean-vol."""
    y = returns.dropna().astype(float)
    mod = MarkovRegression(y, k_regimes=k_regimes, trend="c", switching_variance=switching_variance)
    res = mod.fit(disp=False, maxiter=300)

    filt = np.asarray(res.filtered_marginal_probabilities)
    smooth = np.asarray(res.smoothed_marginal_probabilities)

    # Order regimes from Stress (lowest mean / highest variance) to Calm (highest mean / lowest var)
    scores = []
    for k in range(k_regimes):
        mu_k = float(res.params.get(f"const[{k}]", 0.0))
        sig2_k = float(res.params.get(f"sigma2[{k}]", 1e-4))
        scores.append(mu_k / max(np.sqrt(sig2_k), 1e-6))
    order = np.argsort(scores)  # 0=worst (Risk-Off), k-1=best (Risk-On)

    filt_ord = filt[:, order]
    smooth_ord = smooth[:, order]

    # Project 3-state MSReg onto 5 ordinal regimes (0->0, 1->2, 2->4 with soft mass)
    probs_5 = np.zeros((len(y), 5), dtype=float)
    if k_regimes == 3:
        probs_5[:, 0] = 0.85 * filt_ord[:, 0]
        probs_5[:, 1] = 0.15 * filt_ord[:, 0] + 0.15 * filt_ord[:, 1]
        probs_5[:, 2] = 0.70 * filt_ord[:, 1]
        probs_5[:, 3] = 0.15 * filt_ord[:, 1] + 0.15 * filt_ord[:, 2]
        probs_5[:, 4] = 0.85 * filt_ord[:, 2]
        probs_5 = probs_5 / probs_5.sum(axis=1, keepdims=True)
    else:
        probs_5 = filt_ord

    return {
        "result": res,
        "index": y.index,
        "filtered_probs_3": filt_ord,
        "smoothed_probs_3": smooth_ord,
        "filtered_probs_5": probs_5,
        "aic": float(res.aic),
        "bic": float(res.bic),
        "llf": float(res.llf),
    }
