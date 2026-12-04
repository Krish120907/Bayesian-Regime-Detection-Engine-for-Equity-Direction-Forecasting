"""Stage S5 unit and acceptance tests for Bayesian RS-VAR(1)."""

from __future__ import annotations

import numpy as np
import pytest

from regime.models.rsvar import compute_regime_irf, fit_bayesian_rsvar
from regime.utils.config import PROJECT_ROOT


@pytest.mark.slow
def test_rsvar_synthetic() -> None:
    rng = np.random.default_rng(42)
    k, d = 2, 3
    trans = np.array([[0.92, 0.08], [0.06, 0.94]])
    c = np.array([[-0.6, 0.4, -0.3], [0.6, -0.4, 0.3]])
    A = np.array([np.eye(d) * 0.25, np.eye(d) * 0.15])
    L = np.array([np.eye(d) * 0.6, np.eye(d) * 0.4])

    n = 350
    Y = np.zeros((n, d), dtype=float)
    s = np.zeros(n, dtype=int)
    s[0] = 1
    for t in range(1, n):
        s[t] = rng.choice(k, p=trans[s[t - 1]])
        Y[t] = c[s[t]] + A[s[t]] @ Y[t - 1] + L[s[t]] @ rng.normal(size=d)

    res = fit_bayesian_rsvar(
        Y, n_states=2, num_chains=2, num_warmup=250, num_samples=250, target_accept_prob=0.95, seed=42
    )
    assert res["diagnostics"]["rhat_max"] < 1.05
    assert res["diagnostics"]["n_divergences"] == 0
    assert res["c_mean"][0, 0] < res["c_mean"][1, 0]


@pytest.mark.unit
def test_irf_shape_and_sign() -> None:
    A = np.zeros((5, 2, 3, 3))
    L = np.tile(np.eye(3), (5, 2, 1, 1))
    irf = compute_regime_irf(A, L, shock_var_idx=1, shock_sign=-1.0, horizon=10)
    assert irf["mean"].shape == (2, 11, 3)
    assert irf["mean"][0, 0, 1] == pytest.approx(-1.0)


@pytest.mark.acceptance
def test_s5_rsvar_acceptance() -> None:
    diag = PROJECT_ROOT / "reports" / "validation_pack" / "rsvar_diagnostics.md"
    fig = PROJECT_ROOT / "reports" / "figures" / "s5_rsvar_irf.png"
    nc = PROJECT_ROOT / "models" / "artifacts" / "bayes_rsvar.nc"
    assert diag.exists(), "Run S5 RS-VAR runner first"
    assert fig.exists()
    assert nc.exists()
