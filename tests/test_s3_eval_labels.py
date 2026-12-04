"""Stage S3 unit and acceptance tests for scoring, skill, splits, and HMM labels."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss as sk_log_loss

from regime.evaluation.scoring import brier_score, ece_score, log_loss_score, murphy_decomposition, rps_score
from regime.evaluation.skill import climatology_probs, persistence_probs, skill_score
from regime.evaluation.splits import purged_kfold_splits, walk_forward_splits
from regime.features.build import PROCESSED_FEATURES_PATH
from regime.labels.hmm_labels import (
    HMM_LABEL_FEATURES,
    LABELS_WF_PATH,
    fit_best_gaussian_hmm,
    forward_filter_gaussian_hmm,
    generate_walk_forward_labels,
)
from regime.labels.mapping import apply_state_mapping, map_states_to_regimes
from regime.features.build import WindowScaler


@pytest.mark.unit
def test_scoring_analytical_and_sklearn() -> None:
    y = np.array([0, 1, 2, 3, 4])
    perfect = np.eye(5)
    assert rps_score(y, perfect) == pytest.approx(0.0)
    assert brier_score(y, perfect) == pytest.approx(0.0)
    assert ece_score(y, perfect) == pytest.approx(0.0)

    uniform = np.full((5, 5), 0.2)
    # Analytical RPS for uniform over K=5:
    # For y=0: sum_{k=0}^3 ((k+1)/5 - 1)^2 / 4 = (0.8^2 + 0.6^2 + 0.4^2 + 0.2^2)/4 = 1.2/4 = 0.30
    # Mean across y=0..4: 0.22
    expected_rps = np.mean(
        [
            np.sum([(np.cumsum(uniform[i])[k] - (1.0 if k >= y[i] else 0.0)) ** 2 for k in range(4)]) / 4.0
            for i in range(5)
        ]
    )
    assert rps_score(y, uniform) == pytest.approx(expected_rps)

    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(5), size=50)
    y50 = rng.integers(0, 5, size=50)
    assert log_loss_score(y50, p) == pytest.approx(sk_log_loss(y50, p, labels=[0, 1, 2, 3, 4]))
    murphy = murphy_decomposition(y50, p)
    assert len(murphy) == 5


@pytest.mark.unit
def test_rps_ordinal_property() -> None:
    y = np.array([0])
    p_near = np.array([[0.1, 0.9, 0.0, 0.0, 0.0]])
    p_far = np.array([[0.1, 0.0, 0.0, 0.0, 0.9]])
    assert rps_score(y, p_near) < rps_score(y, p_far)


@pytest.mark.unit
def test_skill_persistence_no_future() -> None:
    y = np.array([0, 4, 2, 1, 3])
    p_pers = persistence_probs(y, eps=0.05)
    # Day 0 cannot use y[0]; day 1 uses y[0]=0
    assert np.allclose(p_pers[0], 0.2)
    assert np.argmax(p_pers[1]) == 0
    assert np.argmax(p_pers[2]) == 4
    clim = climatology_probs(np.array([0, 0, 1, 2, 3, 4]), n_eval=5)
    assert clim.shape == (5, 5)
    assert skill_score(0.15, 0.20) == pytest.approx(0.25)


@pytest.mark.unit
def test_splits_purge_and_holdout() -> None:
    idx = pd.date_range("2010-01-01", periods=2500, freq="B")
    folds, holdout = walk_forward_splits(idx, min_train_days=1000, step_days=63, holdout_months=15)
    assert len(folds) > 0
    for f in folds:
        assert f.test_start - f.train_end == 31  # label_horizon=21 + embargo=10
        assert f.test_end <= holdout.start
    pk = purged_kfold_splits(500, n_splits=5, label_horizon=21, embargo_days=10)
    assert len(pk) == 5
    for tr, te in pk:
        assert len(np.intersect1d(tr, te)) == 0


@pytest.mark.unit
def test_label_no_leak() -> None:
    if not PROCESSED_FEATURES_PATH.exists():
        pytest.skip("Features not yet built")
    feats = pd.read_parquet(PROCESSED_FEATURES_PATH)[HMM_LABEL_FEATURES].dropna()
    w = feats.iloc[:1500]
    scaler = WindowScaler()
    X_w = scaler.fit_transform(w).to_numpy()
    m1 = fit_best_gaussian_hmm(X_w, n_states=5, n_restarts=3, seed=42)
    f1 = forward_filter_gaussian_hmm(m1, X_w)
    # Truncate at 1200 with fixed model: filtered prob at t=1199 must match identically
    f2 = forward_filter_gaussian_hmm(m1, X_w[:1200])
    np.testing.assert_allclose(f1[1199], f2[1199], atol=1e-12)


@pytest.mark.acceptance
def test_s3_eval_and_labels_episode_sanity() -> None:
    """Verify OOF labels built & episode sanity: March 2020 Risk-Off/Post-Shock vs Jan-Feb 2020 Risk-On."""
    assert LABELS_WF_PATH.exists(), "Run `make labels` first"
    labels = pd.read_parquet(LABELS_WF_PATH)
    assert len(labels) > 1000
    assert set(["prob_0", "prob_1", "prob_2", "prob_3", "prob_4"]).issubset(labels.columns)

    # Check episode sanity on March 2020 COVID crash vs Jan-Feb 2020 calm bull
    mar_2020 = labels.loc["2020-03-01":"2020-03-31"]
    jan_feb_2020 = labels.loc["2020-01-01":"2020-02-20"]
    assert len(mar_2020) >= 15
    assert len(jan_feb_2020) >= 20

    risk_off_share_mar = float((mar_2020["regime_label"] == 0).mean())
    stress_share_mar = float((mar_2020["regime_label"].isin([0, 1])).mean())
    risk_on_share_jf = float((jan_feb_2020["regime_label"].isin([3, 4])).mean())
    strict_risk_on_jf = float((jan_feb_2020["regime_label"] == 4).mean())

    assert risk_off_share_mar > 0.60 or stress_share_mar > 0.70, (
        f"March 2020 Risk-Off={risk_off_share_mar:.2f}, Stress={stress_share_mar:.2f}"
    )
    assert strict_risk_on_jf > 0.50 or risk_on_share_jf > 0.60, (
        f"Jan-Feb 2020 Risk-On={strict_risk_on_jf:.2f}, Upper={risk_on_share_jf:.2f}"
    )
