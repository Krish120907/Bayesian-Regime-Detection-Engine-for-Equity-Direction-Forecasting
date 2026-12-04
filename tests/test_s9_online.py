"""Stage S9 unit and acceptance tests for Particle Filter, BOCPD, streaming, and reconciliation."""

from __future__ import annotations

import numpy as np
import pytest

from regime.models.bayes_hmm import forward_backward_numpy
from regime.online.bocpd import run_bocpd_sequence
from regime.online.particle_filter import run_particle_filter
from regime.online.reconcile import calibrate_retrain_threshold, compute_reconciliation_gap
from regime.online.streaming import StreamingTransitionUpdater
from regime.utils.config import PROJECT_ROOT


@pytest.mark.unit
def test_pf_matches_forward_algorithm() -> None:
    rng = np.random.default_rng(123)
    start = np.array([0.2, 0.3, 0.5])
    trans = np.array([[0.90, 0.06, 0.04], [0.05, 0.90, 0.05], [0.03, 0.05, 0.92]])
    mu = np.array([-0.02, 0.0, 0.02])
    sig = np.array([0.01, 0.008, 0.008])

    n = 250
    s = np.zeros(n, dtype=int)
    y = np.zeros(n, dtype=float)
    s[0] = 2
    y[0] = rng.normal(mu[s[0]], sig[s[0]])
    for t in range(1, n):
        s[t] = rng.choice(3, p=trans[s[t - 1]])
        y[t] = rng.normal(mu[s[t]], sig[s[t]])

    exact_filt, _ = forward_backward_numpy(y, start, trans, mu, sig)
    pf_res = run_particle_filter(y, start, trans, mu, sig, n_particles=10000, seed=123)
    mae = float(np.mean(np.abs(pf_res["filtered_probs"] - exact_filt)))
    assert mae < 0.03, f"PF vs forward MAE {mae:.4f} >= 0.03"
    assert pf_res["mean_ess"] > 5000
    assert pf_res["min_ess"] > 10


@pytest.mark.unit
def test_bocpd_synthetic_changepoint() -> None:
    rng = np.random.default_rng(99)
    x1 = rng.normal(0.0, 0.5, size=150)
    x2 = rng.normal(3.5, 0.5, size=100)
    x = np.concatenate([x1, x2])

    res = run_bocpd_sequence(x, hazard=1.0 / 100.0, max_run_length=250, alarm_run_window=5)
    # Check low FP rate in stationary block (after initial 15-step warmup)
    fp_rate = float(np.mean(res["p_recent_cp"][15:150] > 0.5))
    assert fp_rate < 0.05, f"BOCPD FP rate {fp_rate:.3f} >= 0.05"
    # Check firing within 5 steps after changepoint at t=150
    post_cp = res["p_recent_cp"][150:156]
    assert np.max(post_cp) > 0.5, f"BOCPD missed changepoint: max={np.max(post_cp):.3f}"


@pytest.mark.unit
def test_streaming_and_reconcile() -> None:
    upd = StreamingTransitionUpdater(n_states=3)
    for _ in range(10):
        mat = upd.update(np.array([0.8, 0.15, 0.05]))
    np.testing.assert_allclose(mat.sum(axis=1), 1.0)
    p = np.tile([0.7, 0.2, 0.1], (20, 1))
    q = np.tile([0.65, 0.25, 0.1], (20, 1))
    gap = compute_reconciliation_gap(p, q, overlap_days=20)
    assert gap == pytest.approx(0.05)
    thr = calibrate_retrain_threshold(np.array([0.02, 0.04, 0.08]))
    assert thr >= 0.05


@pytest.mark.acceptance
def test_s9_online_acceptance() -> None:
    import pandas as pd

    bocpd_tbl = PROJECT_ROOT / "reports" / "tables" / "bocpd_hazard_tuning.csv"
    assert bocpd_tbl.exists(), "Run S9 online loop / BOCPD tuning first"
    df = pd.read_csv(bocpd_tbl)
    assert len(df) >= 1
    assert "covid_lag_days" in df.columns
    assert "fp_2019_per_year" in df.columns
