"""Stage S10 unit and acceptance tests for Split, APS, ACI, and Mondrian conformal prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from regime.conformal.aci import run_aci_online
from regime.conformal.aps import fit_aps_threshold, predict_aps_sets
from regime.conformal.diagnostics import apply_temperature_scaling, evaluate_conformal_sets, fit_temperature_scaler
from regime.conformal.mondrian import fit_mondrian_thresholds, predict_mondrian_sets
from regime.conformal.split import fit_split_conformal_threshold, predict_conformal_sets
from regime.utils.config import PROJECT_ROOT


@pytest.mark.unit
def test_conformal_coverage_exchangeable() -> None:
    rng = np.random.default_rng(42)
    n = 1500
    y = rng.integers(0, 5, size=n)
    logits = rng.normal(0, 1.0, size=(n, 5))
    logits[np.arange(n), y] += 1.5
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)

    q_split = fit_split_conformal_threshold(probs[:750], y[:750], alpha=0.10)
    sets_split, conv = predict_conformal_sets(probs[750:], q_hat=q_split)
    ev = evaluate_conformal_sets(sets_split, y[750:])
    assert ev["coverage"] >= 0.90 - 0.025
    assert np.all((conv >= 0.0) & (conv <= 1.0))

    q_aps = fit_aps_threshold(probs[:750], y[:750], alpha=0.10, randomized=True, seed=42)
    sets_aps, _ = predict_aps_sets(probs[750:], q_hat=q_aps, randomized=True, seed=42)
    ev_aps = evaluate_conformal_sets(sets_aps, y[750:])
    assert ev_aps["coverage"] >= 0.90 - 0.025


@pytest.mark.unit
def test_aci_tracks_target_under_shift() -> None:
    rng = np.random.default_rng(7)
    n = 1200
    y = rng.integers(0, 5, size=n)
    logits = rng.normal(0, 1.0, size=(n, 5))
    # First half well-separated, second half degraded under distribution shift
    logits[:600, :][np.arange(600), y[:600]] += 2.2
    logits[600:, :][np.arange(600), y[600:]] += 0.4
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)

    res = run_aci_online(probs, y, alpha_target=0.10, gamma=0.02, cal_window=150)
    cov = res["empirical_coverage"]
    assert abs(cov - 0.90) <= 0.025, f"ACI coverage under shift={cov:.3f}"


@pytest.mark.unit
def test_mondrian_per_class() -> None:
    rng = np.random.default_rng(11)
    n = 3000
    y = rng.choice([0, 1, 2, 3, 4], size=n, p=[0.1, 0.15, 0.25, 0.25, 0.25])
    logits = rng.normal(0, 1.0, size=(n, 5))
    logits[np.arange(n), y] += 1.6
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)

    thr = fit_mondrian_thresholds(probs[:1500], y[:1500], alpha=0.10, min_class_count=20)
    sets_m, _ = predict_mondrian_sets(probs[1500:], thr)
    ev = evaluate_conformal_sets(sets_m, y[1500:])
    for cls_id, stats_c in ev["per_class"].items():
        if stats_c["count"] >= 30:
            assert stats_c["coverage"] >= 0.90 - 0.05, f"Class {cls_id} cov={stats_c['coverage']:.3f}"


@pytest.mark.unit
def test_temperature_scaler_preserves_simplex() -> None:
    rng = np.random.default_rng(3)
    p = rng.dirichlet(np.ones(5), size=100)
    y = rng.integers(0, 5, size=100)
    T = fit_temperature_scaler(p, y)
    p_cal = apply_temperature_scaling(p, T)
    np.testing.assert_allclose(p_cal.sum(axis=1), 1.0, atol=1e-6)


@pytest.mark.acceptance
def test_s10_conformal_acceptance() -> None:
    tbl_path = PROJECT_ROOT / "reports" / "tables" / "conformal_summary.csv"
    assert tbl_path.exists(), "Run S10 conformal evaluation first"
    df = pd.read_csv(tbl_path)
    assert "aci_coverage" in df.columns
    assert len(df) >= 1
