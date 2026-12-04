"""Stage S4 unit and acceptance tests for classical and Bayesian HMMs."""

from __future__ import annotations

import numpy as np
import pytest

from regime.labels.hmm_labels import fit_best_gaussian_hmm, forward_filter_gaussian_hmm
from regime.models.bayes_hmm import fit_bayesian_hmm
from regime.models.hmm import test_geometric_durations as run_geom_duration_test
from regime.utils.config import PROJECT_ROOT


@pytest.mark.unit
def test_hmm_recovers_synthetic() -> None:
    rng = np.random.default_rng(42)
    trans = np.array(
        [
            [0.92, 0.05, 0.03],
            [0.04, 0.92, 0.04],
            [0.03, 0.05, 0.92],
        ]
    )
    means = np.array([-0.025, 0.0, 0.025])
    stds = np.array([0.010, 0.008, 0.008])

    n = 1500
    states = np.zeros(n, dtype=int)
    obs = np.zeros(n, dtype=float)
    states[0] = 2
    obs[0] = rng.normal(means[states[0]], stds[states[0]])
    for t in range(1, n):
        states[t] = rng.choice(3, p=trans[states[t - 1]])
        obs[t] = rng.normal(means[states[t]], stds[states[t]])

    X = obs.reshape(-1, 1)
    model = fit_best_gaussian_hmm(X, n_states=3, n_restarts=10, seed=42)
    filt = forward_filter_gaussian_hmm(model, X)
    pred_raw = np.argmax(filt, axis=1)

    order = np.argsort(model.means_.ravel())
    inv = {int(raw): int(ord_s) for ord_s, raw in enumerate(order)}
    pred_ord = np.array([inv[int(s)] for s in pred_raw])
    acc = float(np.mean(pred_ord == states))
    assert acc > 0.80, f"Synthetic HMM accuracy {acc:.3f} <= 0.80"


@pytest.mark.unit
def test_duration_test_runs() -> None:
    states = np.repeat([0, 1, 2, 0, 1, 2], 25)
    trans = np.eye(3) * 0.90 + 0.05 * (1 - np.eye(3))
    df = run_geom_duration_test(states, trans)
    assert len(df) == 3
    assert "p_value_geom" in df.columns


@pytest.mark.slow
def test_bayes_hmm_synthetic() -> None:
    rng = np.random.default_rng(7)
    trans = np.array(
        [
            [0.93, 0.04, 0.03],
            [0.04, 0.92, 0.04],
            [0.02, 0.04, 0.94],
        ]
    )
    means = np.array([-0.020, 0.0, 0.020])
    stds = np.array([0.009, 0.007, 0.007])

    n = 600
    states = np.zeros(n, dtype=int)
    obs = np.zeros(n, dtype=float)
    states[0] = 1
    obs[0] = rng.normal(means[states[0]], stds[states[0]])
    for t in range(1, n):
        states[t] = rng.choice(3, p=trans[states[t - 1]])
        obs[t] = rng.normal(means[states[t]], stds[states[t]])

    res = fit_bayesian_hmm(
        obs,
        n_states=3,
        num_chains=2,
        num_warmup=400,
        num_samples=400,
        target_accept_prob=0.95,
        seed=7,
    )
    assert res["diagnostics"]["rhat_max"] < 1.02
    assert res["diagnostics"]["n_divergences"] == 0
    np.testing.assert_allclose(res["mu_mean"], means, atol=0.005)


@pytest.mark.acceptance
def test_s4_models_acceptance() -> None:
    """Verify BIC table, duration test, diagnostics report, and Bayes HMM convergence or honest flag."""
    bic_path = PROJECT_ROOT / "reports" / "tables" / "hmm_bic_comparison.csv"
    dur_path = PROJECT_ROOT / "reports" / "tables" / "hmm_duration_test.csv"
    diag_path = PROJECT_ROOT / "reports" / "validation_pack" / "bayes_hmm_diagnostics.md"
    nc_path = PROJECT_ROOT / "models" / "artifacts" / "bayes_hmm.nc"

    assert bic_path.exists(), "Run S4 models first"
    assert dur_path.exists()
    assert diag_path.exists()
    assert nc_path.exists()

    diag_text = diag_path.read_text(encoding="utf-8")
    assert "Final Status: **OK**" in diag_text, f"Bayesian HMM did not pass diagnostics:\n{diag_text}"
