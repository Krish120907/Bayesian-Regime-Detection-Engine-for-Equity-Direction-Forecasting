"""Stage S6 unit and acceptance tests for Bayesian Deep Learning."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from regime.models.bdl import (
    decompose_uncertainty,
    fit_deep_ensemble,
    fit_mc_dropout,
    fit_variational_bnn,
    predict_deep_ensemble,
    predict_mc_dropout,
    predict_variational_bnn,
)
from regime.utils.config import PROJECT_ROOT


@pytest.mark.unit
def test_bdl_shapes_probs_and_seed() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 12)).astype(np.float32)
    y = rng.integers(0, 5, size=120)

    m1 = fit_mc_dropout(X, y, hidden_dims=(16, 8), epochs=5, seed=42)
    p1 = predict_mc_dropout(m1, X[:20], mc_samples=15, seed=42)
    m2 = fit_mc_dropout(X, y, hidden_dims=(16, 8), epochs=5, seed=42)
    p2 = predict_mc_dropout(m2, X[:20], mc_samples=15, seed=42)

    assert p1["mean_probs"].shape == (20, 5)
    np.testing.assert_allclose(p1["mean_probs"].sum(axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(p1["mean_probs"], p2["mean_probs"], atol=1e-5)
    assert np.all(p1["epistemic"] >= 0.0)
    assert np.all(p1["aleatoric"] >= 0.0)

    vb = fit_variational_bnn(X, y, hidden_dims=(16, 8), epochs=5, seed=42)
    pv = predict_variational_bnn(vb, X[:20], mc_samples=10, seed=42)
    assert pv["mean_probs"].shape == (20, 5)
    np.testing.assert_allclose(pv["mean_probs"].sum(axis=1), 1.0, atol=1e-5)

    ens = fit_deep_ensemble(X, y, n_members=3, hidden_dims=(16, 8), epochs=5, seed=42)
    pe = predict_deep_ensemble(ens, X[:20])
    assert pe["mean_probs"].shape == (20, 5)
    np.testing.assert_allclose(pe["mean_probs"].sum(axis=1), 1.0, atol=1e-5)


@pytest.mark.unit
def test_uncertainty_decomposition_bounds() -> None:
    # Identical samples -> zero epistemic uncertainty
    s = np.tile(np.array([[0.7, 0.1, 0.1, 0.05, 0.05]]), (10, 4, 1))
    u = decompose_uncertainty(s)
    np.testing.assert_allclose(u["epistemic"], 0.0, atol=1e-10)
    assert np.all(u["aleatoric"] > 0.0)


@pytest.mark.acceptance
def test_s6_bdl_acceptance() -> None:
    comp_path = PROJECT_ROOT / "reports" / "tables" / "bdl_oof_comparison.csv"
    shap_path = PROJECT_ROOT / "reports" / "tables" / "bdl_shap_milestones.csv"
    assert comp_path.exists(), "Run S6 BDL runner first"
    assert shap_path.exists()
    df = pd.read_csv(comp_path)
    assert len(df) == 3
    assert set(df["model"]) == {"mc_dropout", "variational_bnn", "deep_ensemble"}
    for col in ["rps", "logloss", "brier", "ece", "mean_epistemic", "mean_aleatoric"]:
        assert col in df.columns
        assert df[col].notna().all()
