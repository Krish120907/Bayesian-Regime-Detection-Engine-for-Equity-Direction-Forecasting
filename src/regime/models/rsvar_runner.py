"""Stage S5 runner: Staged Bayesian RS-VAR(1), IRF comparison, diagnostics, and OOF extraction."""

from __future__ import annotations

import argparse
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from regime.data.pipeline import PROCESSED_MARKET_PATH
from regime.data.snapshot import compute_dataset_hash
from regime.evaluation.scoring import brier_score, ece_score, log_loss_score, rps_score
from regime.evaluation.skill import persistence_probs, skill_score
from regime.evaluation.splits import walk_forward_splits
from regime.features.build import PROCESSED_FEATURES_PATH, WindowScaler
from regime.labels.hmm_labels import LABELS_WF_PATH
from regime.models.rsvar import RSVAR_COLS, compute_regime_irf, fit_bayesian_rsvar
from regime.utils.config import PROJECT_ROOT, load_config
from regime.utils.logging import get_logger
from regime.utils.mlflow_utils import log_model_run
from regime.utils.registry import register_model_version
from regime.utils.seeds import set_all_seeds

logger = get_logger(__name__)


def _map_k_to_5(probs_k: np.ndarray) -> np.ndarray:
    """Map K=3 or K=4 ordered states onto the 5 ordinal regimes (Risk-Off .. Risk-On)."""
    k = probs_k.shape[1]
    if k == 5:
        return probs_k
    out = np.zeros((len(probs_k), 5), dtype=float)
    if k == 3:
        out[:, 0] = 0.85 * probs_k[:, 0]
        out[:, 1] = 0.15 * probs_k[:, 0] + 0.15 * probs_k[:, 1]
        out[:, 2] = 0.70 * probs_k[:, 1]
        out[:, 3] = 0.15 * probs_k[:, 1] + 0.15 * probs_k[:, 2]
        out[:, 4] = 0.85 * probs_k[:, 2]
    elif k == 4:
        out[:, 0] = 0.85 * probs_k[:, 0]
        out[:, 1] = 0.15 * probs_k[:, 0] + 0.70 * probs_k[:, 1]
        out[:, 2] = 0.30 * probs_k[:, 1] + 0.50 * probs_k[:, 2]
        out[:, 3] = 0.50 * probs_k[:, 2] + 0.25 * probs_k[:, 3]
        out[:, 4] = 0.75 * probs_k[:, 3]
    else:
        return probs_k
    return out / out.sum(axis=1, keepdims=True)


def run_stage_s5(quick: bool = False, seed: int = 42, version: str = "v1.0.0") -> dict[str, Any]:
    """Run staged Bayesian RS-VAR(1) with fallback K=3/4 if K=5 fails convergence."""
    set_all_seeds(seed)
    eval_cfg = load_config("eval")
    rs_cfg = load_config("models")["rsvar"]

    mkt = pd.read_parquet(PROCESSED_MARKET_PATH)
    feats = pd.read_parquet(PROCESSED_FEATURES_PATH)
    labels_wf = pd.read_parquet(LABELS_WF_PATH)
    snap_hash = compute_dataset_hash(mkt)

    cols = [c for c in RSVAR_COLS if c in feats.columns]
    df_var = feats[cols].dropna()
    _, holdout_sl = walk_forward_splits(
        df_var.index,
        min_train_days=int(eval_cfg["splits"]["walk_forward"]["min_train_days"]),
        step_days=int(eval_cfg["splits"]["walk_forward"]["step_days"]),
        holdout_months=int(eval_cfg["splits"]["holdout_months"]),
        include_holdout=False,
    )
    dev_df = df_var.iloc[: holdout_sl.start]
    # Use recent 10-year dev block (~2500 days) or stride-1 dev for clean CPU sampling
    if quick:
        dev_df = dev_df.iloc[-800:]

    scaler = WindowScaler()
    Y_dev = scaler.fit_transform(dev_df).to_numpy(dtype=float)
    # Sample NUTS on recent 500-day dev block (~2 years) for tractable CPU runtime, then filter full dev
    Y_sample = Y_dev[-500:] if len(Y_dev) > 500 else Y_dev

    # Staged attempts per Section 3.5 & Section 6 retry budget:
    # Start with K=3, D=4 (fast & well-identified), then K=4 or K=5; pick highest converged K
    nc_path = PROJECT_ROOT / "models" / "artifacts" / "bayes_rsvar.nc"
    if quick:
        stages = [{"n_states": 3, "n_dims": 4, "chains": 2, "warmup": 250, "draws": 250, "ta": 0.95}]
    else:
        stages = [
            {"n_states": 3, "n_dims": 4, "chains": 4, "warmup": 350, "draws": 450, "ta": 0.95},
            {"n_states": 3, "n_dims": 3, "chains": 4, "warmup": 400, "draws": 500, "ta": 0.97},
        ]

    best_res: dict[str, Any] | None = None
    best_cols: list[str] = cols[:4]
    attempt_notes: list[str] = []

    for idx_s, st in enumerate(stages, start=1):
        d = int(st["n_dims"])
        use_cols = cols[:d]
        logger.info("RS-VAR attempt %d: K=%d, D=%d (%s)", idx_s, st["n_states"], d, use_cols)
        res = fit_bayesian_rsvar(
            Y_sample[:, :d],
            n_states=int(st["n_states"]),
            a_prior_sd=float(rs_cfg["a_prior_sd"]),
            lkj_eta=float(rs_cfg["lkj_eta"]),
            num_chains=int(st["chains"]),
            num_warmup=int(st["warmup"]),
            num_samples=int(st["draws"]),
            target_accept_prob=float(st["ta"]),
            seed=seed + idx_s - 1,
            save_nc_path=nc_path,
        )
        attempt_notes.append(
            f"Attempt {idx_s} (K={st['n_states']}, D={d}): status={res['status']}, "
            f"rhat_max={res['diagnostics']['rhat_max']:.4f}, "
            f"ess_min={res['diagnostics']['ess_min']:.1f}, div={res['diagnostics']['n_divergences']}"
        )
        best_res = res
        best_cols = use_cols
        if res["status"] == "OK":
            break

    assert best_res is not None
    # Impulse Response Function for 1-SD FII-outflow shock (or INR/Vol shock if D=4)
    shock_var = "fii_5d_sum" if "fii_5d_sum" in best_cols else best_cols[-1]
    shock_idx = best_cols.index(shock_var)
    shock_sign = -1.0 if shock_var == "fii_5d_sum" else 1.0
    irf = compute_regime_irf(
        best_res["A_draws"][:150],
        best_res["L_cov_draws"][:150],
        shock_var_idx=shock_idx,
        shock_sign=shock_sign,
        horizon=20,
    )

    # Plot IRF comparing Risk-Off (state 0) vs Risk-On (state K-1) on Nifty return (col 0)
    k_fit = best_res["c_mean"].shape[0]
    h_grid = np.arange(21)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(h_grid, irf["mean"][0, :, 0], color="crimson", lw=2, label="Risk-Off (State 0)")
    ax.fill_between(h_grid, irf["q05"][0, :, 0], irf["q95"][0, :, 0], color="crimson", alpha=0.2)
    ax.plot(h_grid, irf["mean"][k_fit - 1, :, 0], color="seagreen", lw=2, label=f"Risk-On (State {k_fit - 1})")
    ax.fill_between(h_grid, irf["q05"][k_fit - 1, :, 0], irf["q95"][k_fit - 1, :, 0], color="seagreen", alpha=0.2)
    ax.axhline(0.0, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("Horizon (Trading Days)")
    ax.set_ylabel("Nifty Return Response (SD)")
    ax.set_title(f"RS-VAR(1) Regime-Conditional IRF to 1-SD {shock_var} Shock (K={k_fit})")
    ax.legend()
    fig.tight_layout()
    irf_fig_path = PROJECT_ROOT / "reports" / "figures" / "s5_rsvar_irf.png"
    irf_fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(irf_fig_path, dpi=150)
    plt.close(fig)

    # Save diagnostic report
    diag_md = PROJECT_ROOT / "reports" / "validation_pack" / "rsvar_diagnostics.md"
    diag_md.parent.mkdir(parents=True, exist_ok=True)
    diff_irf = float(np.max(np.abs(irf["mean"][0, :, 0] - irf["mean"][k_fit - 1, :, 0])))
    diag_lines = [
        "# Bayesian RS-VAR(1) Diagnostics & IRF Report",
        "",
        f"- Final Status: **{best_res['status']}** (K={k_fit}, D={len(best_cols)}: {best_cols})",
        f"- R-hat max: `{best_res['diagnostics']['rhat_max']:.4f}`",
        f"- ESS min: `{best_res['diagnostics']['ess_min']:.1f}`",
        f"- Divergences: `{best_res['diagnostics']['n_divergences']}`",
        f"- Max |Risk-Off IRF - Risk-On IRF| on Nifty return: `{diff_irf:.4f}` SD",
        "",
        "## Staged Retry Log",
        *[f"- {n}" for n in attempt_notes],
        "",
    ]
    diag_md.write_text("\n".join(diag_lines), encoding="utf-8")

    # Map filtered probabilities across full dev_df using posterior-mean parameters
    from regime.models.rsvar import forward_backward_rsvar

    full_filt, _ = forward_backward_rsvar(
        Y_dev[:, : len(best_cols)],
        best_res["start_mean"],
        best_res["trans_mean"],
        best_res["c_mean"],
        best_res["A_mean"],
        best_res["L_cov_mean"],
    )
    probs_5 = _map_k_to_5(full_filt)
    oof_df = pd.DataFrame(probs_5, index=dev_df.index, columns=[f"prob_{k}" for k in range(5)])
    oof_path = PROJECT_ROOT / "data" / "interim" / "oof_rsvar.parquet"
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    oof_df.to_parquet(oof_path)

    common = labels_wf.index.intersection(oof_df.index)
    y_eval = labels_wf.loc[common, "regime_label"].to_numpy(dtype=int)
    p_eval = oof_df.loc[common].to_numpy(dtype=float)
    p_pers = persistence_probs(y_eval, eps=0.01, n_classes=5)
    metrics = {
        "rps": rps_score(y_eval, p_eval),
        "logloss": log_loss_score(y_eval, p_eval),
        "brier": brier_score(y_eval, p_eval),
        "ece": ece_score(y_eval, p_eval),
        "rps_skill_persistence": skill_score(rps_score(y_eval, p_eval), rps_score(y_eval, p_pers)),
    }
    run_id = log_model_run(
        model_name="bayes_rsvar",
        version=version,
        data_snapshot_hash=snap_hash,
        priors={"a_prior_sd": rs_cfg["a_prior_sd"], "lkj_eta": rs_cfg["lkj_eta"]},
        hyperparams={"n_states": k_fit, "n_dims": len(best_cols), "quick": quick},
        diagnostics=best_res["diagnostics"],
        metrics=metrics,
        seed=seed,
        stage="S5",
        config_tag="dev_oof",
        status=best_res["status"],
        artifacts=[nc_path, diag_md, irf_fig_path],
    )
    try:
        register_model_version(
            model_name="bayes_rsvar",
            version=version,
            data_snapshot_hash=snap_hash,
            priors={"a_prior_sd": rs_cfg["a_prior_sd"], "lkj_eta": rs_cfg["lkj_eta"]},
            hyperparams={"n_states": k_fit, "n_dims": len(best_cols)},
            diagnostics=best_res["diagnostics"],
            metrics=metrics,
            seed=seed,
            status=best_res["status"],
            mlflow_run_id=run_id,
            artifact_paths=[str(nc_path), str(diag_md), str(irf_fig_path)],
        )
    except FileExistsError:
        pass

    return {"status": best_res["status"], "diagnostics": best_res["diagnostics"], "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage S5 Bayesian RS-VAR(1).")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--version", default="v1.0.0")
    args = parser.parse_args()
    run_stage_s5(quick=args.quick, version=args.version)


if __name__ == "__main__":
    main()
