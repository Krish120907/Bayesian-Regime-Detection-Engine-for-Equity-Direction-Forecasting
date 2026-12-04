"""Stage S11 unit and acceptance tests for backtest, costs, overlay, DSR, PBO, and MC."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from regime.backtest.costs import compute_transaction_cost
from regime.backtest.engine import run_backtest
from regime.backtest.mc_engine import simulate_regime_mc_paths
from regime.backtest.overfit import compute_pbo_cscv, deflated_sharpe_ratio
from regime.backtest.overlay import compute_overlay_weights
from regime.utils.config import PROJECT_ROOT


@pytest.mark.unit
def test_backtest_no_future_and_costs() -> None:
    dates = pd.date_range("2020-01-01", periods=100, freq="B")
    rng = np.random.default_rng(42)
    rets = pd.Series(rng.normal(0.0005, 0.01, size=100), index=dates)
    probs = np.tile([0.1, 0.1, 0.2, 0.3, 0.3], (100, 1))
    conv = np.full(100, 0.8)

    ov = compute_overlay_weights(probs, conv, dates)
    w = ov["weights"]
    assert np.all((w >= 0.0) & (w <= 1.0))

    bt = run_backtest(rets, w, convictions=conv)
    assert bt["metrics"]["total_cost_drag"] >= 0.0
    assert bt["metrics"]["ann_turnover"] >= 0.0

    # Shift causality: changing future return at t=80 does not alter net_returns before t=80
    rets2 = rets.copy()
    rets2.iloc[80:] = -0.05
    bt2 = run_backtest(rets2, w, convictions=conv)
    np.testing.assert_allclose(bt["net_returns"][:80], bt2["net_returns"][:80], atol=1e-12)

    c = compute_transaction_cost(0.5)
    assert c > 0.0


@pytest.mark.unit
def test_dsr_monotone_in_trials_and_pbo() -> None:
    rng = np.random.default_rng(7)
    r = rng.normal(0.001, 0.01, size=500)
    d1 = deflated_sharpe_ratio(r, n_trials=1)
    d50 = deflated_sharpe_ratio(r, n_trials=50)
    d500 = deflated_sharpe_ratio(r, n_trials=500)
    assert d1["dsr"] >= d50["dsr"] >= d500["dsr"]

    mat = rng.normal(0.0, 0.01, size=(160, 5))
    pbo = compute_pbo_cscv(mat, n_partitions=8)
    assert 0.0 <= pbo <= 1.0


@pytest.mark.unit
def test_mc_engine_outputs() -> None:
    p0 = np.array([0.1, 0.2, 0.3, 0.2, 0.2])
    trans = np.tile(np.eye(5) * 0.9 + 0.025 * (1 - np.eye(5)), (20, 1, 1))
    mu = np.tile([-0.002, 0.0, 0.0003, 0.0006, 0.001], (20, 1))
    sig = np.tile([0.025, 0.018, 0.012, 0.010, 0.008], (20, 1))
    mc = simulate_regime_mc_paths(p0, trans, mu, sig, n_paths=500, horizon_days=120, seed=42)
    assert mc["var_95"] >= mc["cvar_95"]
    assert "Risk-Off" in mc["conditional_statement"]


@pytest.mark.acceptance
def test_s11_backtest_acceptance() -> None:
    bt_path = PROJECT_ROOT / "reports" / "tables" / "backtest_metrics.csv"
    assert bt_path.exists(), "Run S11 backtest first"
    df = pd.read_csv(bt_path)
    for col in ["information_ratio", "tracking_error", "dsr", "pbo"]:
        assert col in df.columns
