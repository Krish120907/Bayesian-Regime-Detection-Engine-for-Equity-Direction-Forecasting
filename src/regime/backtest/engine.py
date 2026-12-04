"""Causal vectorised backtest engine with IR, TE, crisis attribution, and conviction splits."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from regime.backtest.costs import compute_transaction_cost


def _max_drawdown(ret_series: np.ndarray) -> float:
    wealth = np.cumprod(1.0 + ret_series)
    peaks = np.maximum.accumulate(np.insert(wealth, 0, 1.0))[1:]
    dd = wealth / peaks - 1.0
    return float(np.min(dd)) if len(dd) else 0.0


def run_backtest(
    asset_returns: pd.Series,
    weights: np.ndarray,
    convictions: np.ndarray | None = None,
    regimes: np.ndarray | None = None,
    large_cap_one_way_bps: float = 15.0,
    slippage_bps: float = 5.0,
) -> dict[str, Any]:
    """Run causal backtest: weight decided at close of t-1 earns return at day t."""
    r = asset_returns.to_numpy(dtype=float)
    w = np.asarray(weights, dtype=float)
    n = len(r)
    if len(w) != n:
        raise ValueError(f"Length mismatch: returns={n}, weights={len(w)}")

    # Strictly causal shift: w_prev[t] = w[t-1]
    w_prev = np.roll(w, 1)
    w_prev[0] = w[0]
    turnover = np.abs(w - w_prev)
    turnover[0] = 0.0

    costs = compute_transaction_cost(
        turnover,
        large_cap_one_way_bps=large_cap_one_way_bps,
        slippage_bps=slippage_bps,
    )
    # Assume cash/liquid sleeve earns ~6% annualised (~0.023% per trading day)
    cash_rf_daily = 0.06 / 252.0
    gross_ret = w_prev * r + (1.0 - w_prev) * cash_rf_daily
    net_ret = gross_ret - costs

    excess_vs_bh = net_ret - r
    ann_ret = float(np.mean(net_ret) * 252.0)
    ann_vol = float(np.std(net_ret, ddof=1) * np.sqrt(252.0))
    sharpe = ann_ret / max(ann_vol, 1e-12)
    te = float(np.std(excess_vs_bh, ddof=1) * np.sqrt(252.0))
    ir = float((np.mean(excess_vs_bh) * 252.0) / max(te, 1e-12))

    # Crisis attribution windows
    idx = asset_returns.index
    crisis_windows = {
        "2020_covid_feb_jun": ("2020-02-01", "2020-06-30"),
        "2024_election_jun": ("2024-06-01", "2024-06-30"),
    }
    crisis_attr: dict[str, dict[str, float]] = {}
    in_crisis = np.zeros(n, dtype=bool)
    for cname, (s_dt, e_dt) in crisis_windows.items():
        mask = (idx >= pd.Timestamp(s_dt)) & (idx <= pd.Timestamp(e_dt))
        in_crisis |= mask
        if np.any(mask):
            crisis_attr[cname] = {
                "strat_cum_ret": float(np.prod(1.0 + net_ret[mask]) - 1.0),
                "bh_cum_ret": float(np.prod(1.0 + r[mask]) - 1.0),
                "strat_max_dd": _max_drawdown(net_ret[mask]),
                "bh_max_dd": _max_drawdown(r[mask]),
            }
    if np.any(~in_crisis):
        crisis_attr["rest_of_sample"] = {
            "strat_cum_ret": float(np.prod(1.0 + net_ret[~in_crisis]) - 1.0),
            "bh_cum_ret": float(np.prod(1.0 + r[~in_crisis]) - 1.0),
            "strat_max_dd": _max_drawdown(net_ret[~in_crisis]),
            "bh_max_dd": _max_drawdown(r[~in_crisis]),
        }

    # Conviction terciles
    conv_split: dict[str, float] = {}
    if convictions is not None and len(convictions) == n:
        c_arr = np.asarray(convictions, dtype=float)
        q33, q67 = np.quantile(c_arr, [0.33, 0.67])
        for name, m_c in [
            ("low_conv", c_arr <= q33),
            ("mid_conv", (c_arr > q33) & (c_arr <= q67)),
            ("high_conv", c_arr > q67),
        ]:
            if np.sum(m_c) >= 5:
                sub = net_ret[m_c]
                conv_split[f"{name}_sharpe"] = float(np.mean(sub) / max(np.std(sub, ddof=1), 1e-12) * np.sqrt(252.0))

    return {
        "net_returns": net_ret,
        "gross_returns": gross_ret,
        "bh_returns": r,
        "weights_shifted": w_prev,
        "turnover": turnover,
        "costs": costs,
        "metrics": {
            "ann_return": ann_ret,
            "ann_vol": ann_vol,
            "sharpe": sharpe,
            "bh_ann_return": float(np.mean(r) * 252.0),
            "bh_sharpe": float(np.mean(r) / max(np.std(r, ddof=1), 1e-12) * np.sqrt(252.0)),
            "information_ratio": ir,
            "tracking_error": te,
            "max_drawdown": _max_drawdown(net_ret),
            "bh_max_drawdown": _max_drawdown(r),
            "ann_turnover": float(np.mean(turnover) * 252.0),
            "total_cost_drag": float(np.sum(costs)),
            "hit_rate": float(np.mean(net_ret > 0.0)),
        },
        "crisis_attribution": crisis_attr,
        "conviction_terciles": conv_split,
    }
