"""Stage S8 unit and acceptance tests for BMA, stacking, selection, and RegimeContract."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from regime.ensemble.bma import compute_dynamic_bma_weights
from regime.ensemble.contract import HealthFlags, RegimeContract, contracts_to_parquet
from regime.ensemble.stacking import expanding_stacking, fit_simplex_weights
from regime.utils.config import PROJECT_ROOT


@pytest.mark.unit
def test_weights_simplex_and_stacking_no_future() -> None:
    rng = np.random.default_rng(42)
    m, n, k = 3, 400, 5
    y = rng.integers(0, k, size=n)
    probs = rng.dirichlet(np.ones(k), size=(m, n))
    # Make member 0 much stronger
    probs[0, np.arange(n), y] += 2.0
    probs[0] /= probs[0].sum(axis=1, keepdims=True)

    w_bma, p_bma = compute_dynamic_bma_weights(probs, y, halflife_days=63.0, min_weight=0.05)
    np.testing.assert_allclose(w_bma.sum(axis=1), 1.0, atol=1e-8)
    assert np.all(w_bma >= 0.05 - 1e-8)
    np.testing.assert_allclose(p_bma.sum(axis=1), 1.0, atol=1e-8)

    # Stacking causality: truncating at t=300 must give identical weights up to t=300
    w_full, _ = expanding_stacking(probs, y, min_history=100, refit_step=50)
    w_trunc, _ = expanding_stacking(probs[:, :301, :], y[:301], min_history=100, refit_step=50)
    np.testing.assert_allclose(w_full[:301], w_trunc, atol=1e-10)


@pytest.mark.unit
def test_contract_schema_and_roundtrip(tmp_path) -> None:
    c = RegimeContract(
        date="2024-06-04",
        regime_probs=[0.1, 0.2, 0.4, 0.2, 0.1],
        conformal_set=[1, 2, 3],
        conformal_lower=[0.05, 0.15, 0.35, 0.15, 0.05],
        conformal_upper=[0.15, 0.25, 0.45, 0.25, 0.15],
        dominant_model="bayes_hmm",
        dominant_weight=0.45,
        epistemic=0.03,
        aleatoric=0.80,
        health_flags=HealthFlags(bocpd=0.02, recon_gap=0.01, psi_max=0.08, ood=False),
        model_versions={"bayes_hmm": "v1.0.0"},
        data_snapshot_hash="abc123",
        conviction=0.5,
    )
    js = c.model_dump_json()
    c2 = RegimeContract.model_validate_json(js)
    assert c2.date == "2024-06-04"
    pq = contracts_to_parquet([c], tmp_path / "c.parquet")
    df = pd.read_parquet(pq)
    assert len(df) == 1
    assert df["prob_2"].iloc[0] == pytest.approx(0.4)


@pytest.mark.acceptance
def test_s8_ensemble_acceptance() -> None:
    comp_path = PROJECT_ROOT / "reports" / "tables" / "ensemble_vs_members.csv"
    contracts_path = PROJECT_ROOT / "data" / "processed" / "daily_contracts.parquet"
    assert comp_path.exists(), "Run S8 ensemble runner first"
    assert contracts_path.exists()
    df = pd.read_csv(comp_path)
    assert "rps" in df.columns
    assert len(df) >= 2
