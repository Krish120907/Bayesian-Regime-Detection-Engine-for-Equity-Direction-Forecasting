"""Stage S11 runner: 2019-2024 backtest, DSR/PBO, posterior MC, and 3 IC artefacts."""

from __future__ import annotations

import argparse
import json
from typing import Any

import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from regime.backtest.engine import run_backtest
from regime.backtest.ic_artefact import render_ic_artefact
from regime.backtest.mc_engine import simulate_regime_mc_paths
from regime.backtest.overfit import compute_pbo_cscv, count_logged_trials, deflated_sharpe_ratio
from regime.backtest.overlay import compute_overlay_weights
from regime.conformal.aci import run_aci_online
from regime.data.pipeline import PROCESSED_MARKET_PATH
from regime.data.snapshot import compute_dataset_hash
from regime.labels.hmm_labels import LABELS_WF_PATH
from regime.utils.config import PROJECT_ROOT, load_config
from regime.utils.logging import get_logger
from regime.utils.mlflow_utils import EXPERIMENT_LOG_PATH, append_experiment_log

logger = get_logger(__name__)


def run_stage_s11(seed: int = 42, include_holdout: bool = False) -> dict[str, Any]:
    """Run 2019-2024 overlay backtest, DSR/PBO, 10k-path MC, and generate 3 IC artefacts."""
    ov_cfg = load_config("overlay")
    mkt = pd.read_parquet(PROCESSED_MARKET_PATH)
    labels_wf = pd.read_parquet(LABELS_WF_PATH)
    snap_hash = compute_dataset_hash(mkt)

    ens_path = PROJECT_ROOT / "data" / "interim" / "oof_ensemble.parquet"
    probs_df = pd.read_parquet(ens_path) if ens_path.exists() else labels_wf[[f"prob_{k}" for k in range(5)]]

    common = probs_df.index.intersection(labels_wf.index).intersection(mkt.index).sort_values()
    if not include_holdout:
        common = common[(common >= "2019-01-01") & (common <= "2024-12-31")]

    probs = probs_df.loc[common, [f"prob_{k}" for k in range(5)]].to_numpy(dtype=float)
    y_true = labels_wf.loc[common, "regime_label"].to_numpy(dtype=int)
    nifty_ret = mkt["nifty50_close"].pct_change().loc[common].fillna(0.0)

    aci = run_aci_online(probs, y_true, alpha_target=0.10, gamma=0.01, cal_window=min(250, len(common) // 3))
    convictions = aci["convictions"]

    # Primary overlay configuration from configs/overlay.yaml
    o_p = ov_cfg["overlay"]
    c_p = ov_cfg["costs"]
    ov_res = compute_overlay_weights(
        probs,
        convictions,
        common,
        base_weight=float(o_p["base_equity_weight"]),
        max_tilt=float(o_p["max_tilt"]),
        fractional_kelly=float(o_p["fractional_kelly"]),
        hysteresis_enter=float(o_p["hysteresis_enter"]),
        hysteresis_exit=float(o_p["hysteresis_exit"]),
        no_trade_band=float(o_p["no_trade_band"]),
    )
    bt_res = run_backtest(
        nifty_ret,
        ov_res["weights"],
        convictions=convictions,
        regimes=np.argmax(probs, axis=1),
        large_cap_one_way_bps=float(c_p["large_cap_one_way_bps"]),
        slippage_bps=float(c_p["slippage_bps"]),
    )

    # CSCV PBO over overlay configuration grid
    ret_cols = []
    for tilt in [0.05, 0.10, 0.15]:
        for fk in [0.15, 0.25, 0.35]:
            for h_ent in [0.55, 0.60, 0.65]:
                ov_g = compute_overlay_weights(
                    probs, convictions, common, max_tilt=tilt, fractional_kelly=fk, hysteresis_enter=h_ent
                )
                bt_g = run_backtest(nifty_ret, ov_g["weights"])
                ret_cols.append(bt_g["net_returns"])
                append_experiment_log(
                    {
                        "stage": "S11",
                        "model_name": "overlay_grid",
                        "version": "v1.0.0",
                        "config_tag": f"tilt={tilt}_fk={fk}_h={h_ent}",
                        "sharpe": bt_g["metrics"]["sharpe"],
                        "status": "OK",
                    }
                )
    ret_mat = np.column_stack(ret_cols)
    pbo = compute_pbo_cscv(ret_mat, n_partitions=16)

    n_trials, trial_sd = count_logged_trials(EXPERIMENT_LOG_PATH)
    dsr_res = deflated_sharpe_ratio(bt_res["net_returns"], n_trials=n_trials, trial_sharpe_std=trial_sd)

    metrics_row = {
        **bt_res["metrics"],
        **bt_res["conviction_terciles"],
        "dsr": dsr_res["dsr"],
        "n_trials_logged": n_trials,
        "pbo": pbo,
    }
    tbl_dir = PROJECT_ROOT / "reports" / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics_row]).to_csv(tbl_dir / "backtest_metrics.csv", index=False)

    crisis_rows = [{"window": k, **v} for k, v in bt_res["crisis_attribution"].items()]
    pd.DataFrame(crisis_rows).to_csv(tbl_dir / "backtest_crisis_attribution.csv", index=False)

    # Equity curve plot
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(common, np.cumprod(1.0 + bt_res["net_returns"]), label=f"Regime Overlay (Sharpe={metrics_row['sharpe']:.2f})", lw=1.8)
    ax.plot(common, np.cumprod(1.0 + bt_res["bh_returns"]), label=f"Nifty 50 B&H (Sharpe={metrics_row['bh_sharpe']:.2f})", alpha=0.75)
    ax.set_title("Out-of-Sample Backtest (2019-2024): Regime Overlay vs Nifty 50 (Net of Costs)")
    ax.set_ylabel("Growth of 1.0")
    ax.legend()
    fig.tight_layout()
    fig_dir = PROJECT_ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "s11_backtest_equity.png", dpi=150)
    plt.close(fig)

    # 10,000-path Monte Carlo using Bayesian HMM posterior draws (if available)
    nc_path = PROJECT_ROOT / "models" / "artifacts" / "bayes_hmm.nc"
    if nc_path.exists():
        idata = az.from_netcdf(str(nc_path))
        post = idata.posterior
        trans_d = post["trans_probs"].values.reshape(-1, *post["trans_probs"].shape[2:])
        mu_d = post["mu"].values.reshape(-1, post["mu"].shape[-1])
        sig_d = post["sigma"].values.reshape(-1, post["sigma"].shape[-1])
    else:
        trans_d = np.tile(np.eye(5) * 0.90 + 0.025 * (1 - np.eye(5)), (50, 1, 1))
        mu_d = np.tile([-0.002, 0.0, 0.0003, 0.0006, 0.001], (50, 1))
        sig_d = np.tile([0.025, 0.018, 0.012, 0.010, 0.008], (50, 1))

    k_mc = mu_d.shape[1]
    p0_mc = probs[-1] if len(probs[-1]) == k_mc else np.full(k_mc, 1.0 / k_mc)
    mc_res = simulate_regime_mc_paths(p0_mc, trans_d, mu_d, sig_d, n_paths=10000, horizon_days=252, seed=seed)

    fig_mc, ax_mc = plt.subplots(figsize=(9, 4.5))
    h_x = np.arange(1, 253)
    pcts = mc_res["percentiles"]
    ax_mc.fill_between(h_x, pcts["p05"] * 100, pcts["p95"] * 100, alpha=0.2, color="steelblue", label="5th-95th pct")
    ax_mc.fill_between(h_x, pcts["p25"] * 100, pcts["p75"] * 100, alpha=0.35, color="steelblue", label="25th-75th pct")
    ax_mc.plot(h_x, pcts["p50"] * 100, color="navy", lw=2, label="Median")
    ax_mc.axhline(0.0, color="gray", ls="--", lw=0.8)
    ax_mc.set_title(f"Posterior Monte Carlo (10,000 paths, 252d) | VaR95={mc_res['var_95']:.1%} | CVaR95={mc_res['cvar_95']:.1%}")
    ax_mc.set_xlabel("Trading Days Ahead")
    ax_mc.set_ylabel("Cumulative Return (%)")
    ax_mc.legend()
    fig_mc.tight_layout()
    fig_mc.savefig(fig_dir / "s11_mc_fan.png", dpi=150)
    plt.close(fig_mc)

    # Generate 3 IC artefacts on milestone dates
    for dt_str in ["2020-03-23", "2024-06-04", str(common[-1].date())]:
        pos = common.get_indexer([pd.Timestamp(dt_str)], method="nearest")[0]
        render_ic_artefact(
            call_date=str(common[pos].date()),
            probs=probs[pos].tolist(),
            conformal_set=aci["sets"][pos],
            conviction=float(convictions[pos]),
            equity_weight=float(ov_res["weights"][pos]),
            data_snapshot_hash=snap_hash,
            mc_note=mc_res["conditional_statement"],
        )

    return {"metrics": metrics_row, "mc": {"var_95": mc_res["var_95"], "cvar_95": mc_res["cvar_95"], "stmt": mc_res["conditional_statement"]}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage S11 Backtest & MC.")
    parser.add_argument("--include-holdout", action="store_true", help="Touch final 15m holdout (ONLY after freeze-v1).")
    args = parser.parse_args()
    run_stage_s11(include_holdout=args.include_holdout)


if __name__ == "__main__":
    main()
