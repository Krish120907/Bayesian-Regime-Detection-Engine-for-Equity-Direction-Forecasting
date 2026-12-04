"""Stage S12 unit and acceptance tests for explainability, PSI, stability, and reproduce_call."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from regime.explain.psi import compute_psi
from regime.explain.shap_explain import format_regime_rationale
from regime.explain.stability import dominant_regime_flip_rate, retraining_trigger
from regime.utils.config import PROJECT_ROOT


@pytest.mark.unit
def test_psi_and_governance_triggers() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, size=500)
    same = rng.normal(0.0, 1.0, size=500)
    shifted = rng.normal(1.5, 1.0, size=500)
    assert compute_psi(ref, same) < 0.15
    assert compute_psi(ref, shifted) > 0.25

    trig = retraining_trigger(coverage_recent=0.80, psi_max=0.35, recon_gap=0.15, bocpd_p_recent=0.6)
    assert trig["retrain_recommended"] is True
    assert trig["n_flags"] == 4

    p = np.array([[0.8, 0.2], [0.8, 0.2], [0.2, 0.8]])
    assert dominant_regime_flip_rate(p) == pytest.approx(0.5)

    sent, bullets = format_regime_rationale(4, ["ret_21d", "vix_level"], np.array([0.12, -0.04]))
    assert "Risk-On" in sent
    assert len(bullets) == 2


@pytest.mark.acceptance
def test_s12_governance_acceptance() -> None:
    contracts_path = PROJECT_ROOT / "data" / "processed" / "daily_contracts.parquet"
    mc_path = PROJECT_ROOT / "reports" / "model_card" / "MODEL_CARD.md"
    assert contracts_path.exists(), "Run S8 contracts first"
    assert mc_path.exists(), "Generate MODEL_CARD.md first"

    df = pd.read_parquet(contracts_path)
    dates = [df["date"].iloc[10], df["date"].iloc[len(df) // 2], df["date"].iloc[-10]]
    for dt in dates:
        res = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "reproduce_call.py"), "--date", str(dt)],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"reproduce_call failed for {dt}: {res.stdout} {res.stderr}"
