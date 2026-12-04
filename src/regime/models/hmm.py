"""Classical Gaussian HMMs (multivariate and univariate), BIC model selection, and duration tests."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy import stats

from regime.labels.hmm_labels import fit_best_gaussian_hmm, forward_filter_gaussian_hmm
from regime.labels.mapping import apply_state_mapping, map_states_to_regimes
from regime.utils.logging import get_logger

logger = get_logger(__name__)


def count_hmm_params(n_states: int, n_features: int, covariance_type: str = "diag") -> int:
    """Count free parameters in a GaussianHMM for AIC/BIC computation."""
    init_params = n_states - 1
    trans_params = n_states * (n_states - 1)
    mean_params = n_states * n_features
    if covariance_type == "diag":
        cov_params = n_states * n_features
    elif covariance_type == "full":
        cov_params = n_states * n_features * (n_features + 1) // 2
    else:
        cov_params = n_states * n_features
    return init_params + trans_params + mean_params + cov_params


def compare_hmm_states_bic(
    X_scaled: np.ndarray,
    candidate_states: list[int] | None = None,
    n_restarts: int = 20,
    seed: int = 42,
    covariance_type: str = "diag",
) -> tuple[pd.DataFrame, dict[int, GaussianHMM]]:
    """Fit GaussianHMM across candidate state counts (e.g. [3, 5, 7]) and compute AIC/BIC."""
    states_list = candidate_states or [3, 5, 7]
    n_obs, n_feat = X_scaled.shape
    rows: list[dict[str, Any]] = []
    models: dict[int, GaussianHMM] = {}

    for k in states_list:
        model = fit_best_gaussian_hmm(
            X_scaled,
            n_states=k,
            n_restarts=n_restarts,
            seed=seed,
            covariance_type=covariance_type,
        )
        ll = float(model.score(X_scaled))
        n_params = count_hmm_params(k, n_feat, covariance_type=covariance_type)
        aic = 2.0 * n_params - 2.0 * ll
        bic = np.log(n_obs) * n_params - 2.0 * ll
        stickiness = float(np.mean(np.diag(model.transmat_)))
        rows.append(
            {
                "n_states": k,
                "log_likelihood": ll,
                "n_params": n_params,
                "aic": aic,
                "bic": bic,
                "mean_stickiness": stickiness,
            }
        )
        models[k] = model

    return pd.DataFrame(rows).sort_values("n_states"), models


def extract_run_lengths(states: np.ndarray, n_states: int = 5) -> dict[int, np.ndarray]:
    """Extract empirical dwell-time run lengths (in days) for each regime state."""
    runs: dict[int, list[int]] = {k: [] for k in range(n_states)}
    if len(states) == 0:
        return {k: np.array([], dtype=int) for k in range(n_states)}

    cur = int(states[0])
    length = 1
    for s in states[1:]:
        si = int(s)
        if si == cur:
            length += 1
        else:
            runs.setdefault(cur, []).append(length)
            cur = si
            length = 1
    runs.setdefault(cur, []).append(length)
    return {k: np.asarray(v, dtype=int) for k, v in runs.items()}


def test_geometric_durations(
    states: np.ndarray,
    transmat: np.ndarray,
) -> pd.DataFrame:
    """Test whether empirical regime dwell times follow the Markov geometric distribution.

    If geometric (p_exit = 1 - A_kk) is rejected (p < 0.05), also evaluates a
    negative-binomial (HSMM-style) dwell-time fit and compares log-likelihood / AIC.
    """
    n_states = transmat.shape[0]
    runs = extract_run_lengths(states, n_states=n_states)
    rows: list[dict[str, Any]] = []

    for k in range(n_states):
        d = runs[k]
        p_exit = float(np.clip(1.0 - transmat[k, k], 1e-4, 0.9999))
        expected_mean = 1.0 / p_exit
        if len(d) < 5:
            rows.append(
                {
                    "state": k,
                    "n_spells": int(len(d)),
                    "empirical_mean_days": float(np.mean(d)) if len(d) else np.nan,
                    "markov_expected_days": expected_mean,
                    "ks_stat_geom": np.nan,
                    "p_value_geom": np.nan,
                    "geometric_rejected_5pct": False,
                    "nb_r": np.nan,
                    "nb_p": np.nan,
                    "delta_aic_geom_minus_nb": np.nan,
                }
            )
            continue

        # Chi-square / KS goodness-of-fit on discrete run lengths >= 1 against Geom(p_exit)
        ks_res = stats.kstest(d, "geom", args=(p_exit,))
        p_val = float(ks_res.pvalue)
        rejected = p_val < 0.05

        # Negative binomial (r, p) fit via method-of-moments on shifted runs (d - 1 >= 0)
        x = d - 1.0
        mu_x = float(np.mean(x))
        var_x = float(np.var(x, ddof=1)) if len(x) > 1 else mu_x
        if var_x > mu_x + 1e-6 and mu_x > 1e-6:
            nb_r = (mu_x ** 2) / (var_x - mu_x)
            nb_p = mu_x / var_x
            # Wait: scipy.stats.nbinom uses p = success prob = r / (r + mu)
            nb_p_scipy = nb_r / (nb_r + mu_x)
            ll_nb = float(np.sum(stats.nbinom.logpmf(x, nb_r, nb_p_scipy)))
        else:
            nb_r = 1.0
            nb_p_scipy = p_exit
            ll_nb = float(np.sum(stats.geom.logpmf(d, p_exit)))

        ll_geom = float(np.sum(stats.geom.logpmf(d, p_exit)))
        aic_geom = 2.0 * 1 - 2.0 * ll_geom
        aic_nb = 2.0 * 2 - 2.0 * ll_nb

        rows.append(
            {
                "state": k,
                "n_spells": int(len(d)),
                "empirical_mean_days": float(np.mean(d)),
                "markov_expected_days": expected_mean,
                "ks_stat_geom": float(ks_res.statistic),
                "p_value_geom": p_val,
                "geometric_rejected_5pct": bool(rejected),
                "nb_r": float(nb_r),
                "nb_p": float(nb_p_scipy),
                "delta_aic_geom_minus_nb": float(aic_geom - aic_nb),
            }
        )

    return pd.DataFrame(rows)


def fit_classical_hmm_bundle(
    features_df: pd.DataFrame,
    X_scaled: np.ndarray,
    n_states: int = 5,
    n_restarts: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit classical Gaussian HMM, align to ordinal regimes, and compute durations/filtered probs."""
    model = fit_best_gaussian_hmm(X_scaled, n_states=n_states, n_restarts=n_restarts, seed=seed)
    filt_raw = forward_filter_gaussian_hmm(model, X_scaled)
    smooth_raw = model.predict_proba(X_scaled)
    raw_states = np.argmax(filt_raw, axis=1)
    mapping, sig_df = map_states_to_regimes(features_df, raw_states, n_states=n_states)

    filt_probs = apply_state_mapping(filt_raw, mapping)
    smooth_probs = apply_state_mapping(smooth_raw, mapping)

    inv_map = {ord_s: raw_s for raw_s, ord_s in mapping.items()}
    perm = [inv_map[i] for i in range(n_states)]
    trans_ord = model.transmat_[np.ix_(perm, perm)]
    expected_durations = 1.0 / np.clip(1.0 - np.diag(trans_ord), 1e-6, 1.0)

    ord_states = np.argmax(filt_probs, axis=1)
    dur_df = test_geometric_durations(ord_states, trans_ord)

    return {
        "model": model,
        "mapping": mapping,
        "signatures": sig_df,
        "filtered_probs": filt_probs,
        "smoothed_probs": smooth_probs,
        "transmat": trans_ord,
        "expected_durations": expected_durations,
        "stickiness": float(np.mean(np.diag(trans_ord))),
        "duration_test": dur_df,
    }
