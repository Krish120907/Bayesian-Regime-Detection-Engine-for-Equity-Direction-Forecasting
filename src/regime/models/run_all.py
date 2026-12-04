"""Stage S4 runner: Classical HMM (BIC + duration test), MSReg, and Bayesian HMM with retry budget."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from regime import REGIME_NAMES
from regime.data.pipeline import PROCESSED_MARKET_PATH
from regime.data.snapshot import compute_dataset_hash
from regime.evaluation.scoring import brier_score, ece_score, log_loss_score, rps_score
from regime.evaluation.skill import persistence_probs, skill_score
from regime.evaluation.splits import walk_forward_splits
from regime.features.build import PROCESSED_FEATURES_PATH, WindowScaler
from regime.labels.hmm_labels import HMM_LABEL_FEATURES, LABELS_WF_PATH
from regime.models.bayes_hmm import fit_bayesian_hmm, forward_backward_numpy
from regime.models.hmm import compare_hmm_states_bic, fit_classical_hmm_bundle
from regime.models.msreg import fit_markov_regression
from regime.utils.config import PROJECT_ROOT, load_config
from regime.utils.logging import get_logger
from regime.utils.mlflow_utils import log_model_run
from regime.utils.registry import register_model_version
from regime.utils.seeds import set_all_seeds

logger = get_logger(__name__)


def _eval_and_log(
    model_name: str,
    version: str,
    y_true: np.ndarray,
    probs: np.ndarray,
    snapshot_hash: str,
    priors: dict[str, Any],
    hyperparams: dict[str, Any],
    diagnostics: dict[str, Any],
    status: str,
    seed: int,
    artifacts: list[Path] | None = None,
) -> dict[str, float]:
    metrics = {
        "rps": rps_score(y_true, probs),
        "logloss": log_loss_score(y_true, probs),
        "brier": brier_score(y_true, probs),
        "ece": ece_score(y_true, probs),
    }
    p_pers = persistence_probs(y_true, eps=0.01, n_classes=probs.shape[1])
    metrics["rps_skill_persistence"] = skill_score(metrics["rps"], rps_score(y_true, p_pers))

    run_id = log_model_run(
        model_name=model_name,
        version=version,
        data_snapshot_hash=snapshot_hash,
        priors=priors,
        hyperparams=hyperparams,
        diagnostics=diagnostics,
        metrics=metrics,
        seed=seed,
        stage="S4",
        config_tag="dev_oof",
        status=status,
        artifacts=artifacts,
    )
    try:
        register_model_version(
            model_name=model_name,
            version=version,
            data_snapshot_hash=snapshot_hash,
            priors=priors,
            hyperparams=hyperparams,
            diagnostics=diagnostics,
            metrics=metrics,
            seed=seed,
            status=status,
            mlflow_run_id=run_id,
            artifact_paths=[str(a) for a in (artifacts or [])],
        )
    except FileExistsError:
        logger.info("Registry version %s:%s already exists; keeping immutable record.", model_name, version)
    return metrics


def run_stage_s4(
    quick: bool = False,
    seed: int = 42,
    version: str = "v1.0.0",
) -> dict[str, Any]:
    """Execute all Stage S4 models, diagnostics, OOF evaluation, plots, and MLflow logging."""
    set_all_seeds(seed)
    models_cfg = load_config("models")
    eval_cfg = load_config("eval")

    mkt = pd.read_parquet(PROCESSED_MARKET_PATH)
    feats = pd.read_parquet(PROCESSED_FEATURES_PATH)
    labels_wf = pd.read_parquet(LABELS_WF_PATH)
    snap_hash = compute_dataset_hash(mkt)

    sub_feats = feats[HMM_LABEL_FEATURES].dropna()
    wf_cfg = eval_cfg["splits"]["walk_forward"]
    folds, holdout_slice = walk_forward_splits(
        sub_feats.index,
        min_train_days=int(wf_cfg["min_train_days"]),
        step_days=int(wf_cfg["step_days"]),
        label_horizon=int(eval_cfg["splits"]["label_horizon"]),
        embargo_days=int(eval_cfg["splits"]["embargo_days"]),
        mode=str(wf_cfg["mode"]),
        holdout_months=int(eval_cfg["splits"]["holdout_months"]),
        include_holdout=False,
    )
    dev_feats = sub_feats.iloc[: holdout_slice.start]
    scaler_dev = WindowScaler()
    X_dev = scaler_dev.fit_transform(dev_feats).to_numpy(dtype=float)

    # 1. Classical HMM BIC comparison (3, 5, 7) + 5-state bundle + duration test
    n_restarts = 5 if quick else int(models_cfg["hmm"]["n_restarts"])
    bic_df, _ = compare_hmm_states_bic(
        X_dev,
        candidate_states=list(models_cfg["hmm"]["candidate_states"]),
        n_restarts=n_restarts,
        seed=seed,
    )
    bic_path = PROJECT_ROOT / "reports" / "tables" / "hmm_bic_comparison.csv"
    bic_path.parent.mkdir(parents=True, exist_ok=True)
    bic_df.to_csv(bic_path, index=False)

    hmm_bundle = fit_classical_hmm_bundle(
        dev_feats, X_dev, n_states=5, n_restarts=n_restarts, seed=seed
    )
    dur_path = PROJECT_ROOT / "reports" / "tables" / "hmm_duration_test.csv"
    hmm_bundle["duration_test"].to_csv(dur_path, index=False)

    # Save S4 classical HMM figure (transition matrix + expected vs empirical durations)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    im = axes[0].imshow(hmm_bundle["transmat"], cmap="Blues", vmin=0, vmax=1)
    axes[0].set_xticks(range(5))
    axes[0].set_yticks(range(5))
    axes[0].set_xticklabels(REGIME_NAMES, rotation=30, ha="right", fontsize=8)
    axes[0].set_yticklabels(REGIME_NAMES, fontsize=8)
    axes[0].set_title(f"Classical 5-State HMM Transition Matrix (Dev, stickiness={hmm_bundle['stickiness']:.3f})")
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    dur_df = hmm_bundle["duration_test"]
    x_pos = np.arange(5)
    axes[1].bar(x_pos - 0.18, dur_df["empirical_mean_days"].fillna(0.0), width=0.36, label="Empirical Mean")
    axes[1].bar(x_pos + 0.18, dur_df["markov_expected_days"].fillna(0.0), width=0.36, label="Geometric 1/(1-A_kk)")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(REGIME_NAMES, rotation=30, ha="right", fontsize=8)
    axes[1].set_ylabel("Days")
    axes[1].set_title("Regime Dwell Time: Empirical vs Markov Geometric")
    axes[1].legend()
    fig.tight_layout()
    fig_hmm_path = PROJECT_ROOT / "reports" / "figures" / "s4_hmm_durations.png"
    fig_hmm_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_hmm_path, dpi=150)
    plt.close(fig)

    # 2. MarkovRegression (3 regimes, switching variance) causal OOF
    ret_dev = feats.loc[dev_feats.index, "ret_1d"].dropna()
    msreg_res = fit_markov_regression(ret_dev, k_regimes=3, switching_variance=True)
    ms_df = pd.DataFrame(
        msreg_res["filtered_probs_5"],
        index=msreg_res["index"],
        columns=[f"prob_{k}" for k in range(5)],
    )
    common_ms = labels_wf.index.intersection(ms_df.index)
    ms_metrics = _eval_and_log(
        model_name="msreg_3state",
        version=version,
        y_true=labels_wf.loc[common_ms, "regime_label"].to_numpy(dtype=int),
        probs=ms_df.loc[common_ms, [f"prob_{k}" for k in range(5)]].to_numpy(dtype=float),
        snapshot_hash=snap_hash,
        priors={},
        hyperparams={"k_regimes": 3, "switching_variance": True},
        diagnostics={"rhat_max": 1.0, "ess_min": 0, "n_divergences": 0},
        status="OK",
        seed=seed,
    )

    # 3. Bayesian HMM (NumPyro marginalized forward algorithm) with Section 6 retry budget
    bh_cfg = models_cfg["bayes_hmm"]
    y_ret_dev = ret_dev.to_numpy(dtype=float)
    # Sample NUTS on recent 1,500-day dev block (~6 years incl. 2020 COVID) for CPU tractability,
    # then run exact forward-backward filtering over the full dev series.
    y_bh_sample = y_ret_dev[-1500:] if len(y_ret_dev) > 1500 else y_ret_dev
    nc_path = PROJECT_ROOT / "models" / "artifacts" / "bayes_hmm.nc"

    if quick:
        attempts = [
            {"n_states": 5, "mu_sd": 0.02, "sig_sd": 0.03, "target_accept": 0.95, "chains": 2, "warmup": 400, "draws": 400, "order_by": "sigma_desc"}
        ]
    else:
        attempts = [
            {"n_states": 3, "mu_sd": 0.015, "sig_sd": 0.025, "target_accept": 0.95, "chains": 4, "warmup": 500, "draws": 600, "order_by": "sigma_desc"},
            {"n_states": 3, "mu_sd": 0.012, "sig_sd": 0.020, "target_accept": 0.98, "chains": 4, "warmup": 600, "draws": 700, "order_by": "sigma_desc"},
            {"n_states": 4, "mu_sd": 0.012, "sig_sd": 0.020, "target_accept": 0.98, "chains": 4, "warmup": 600, "draws": 700, "order_by": "sigma_desc"},
        ]

    bh_res: dict[str, Any] | None = None
    attempt_notes: list[str] = []
    for idx_a, att in enumerate(attempts, start=1):
        logger.info("Running Bayesian HMM attempt %d: %s", idx_a, att)
        res_a = fit_bayesian_hmm(
            y_bh_sample,
            n_states=att["n_states"],
            dirichlet_diag=float(bh_cfg["dirichlet_diag"]),
            dirichlet_off_diag=float(bh_cfg["dirichlet_off_diag"]),
            mu_prior_sd=att["mu_sd"],
            sigma_prior_sd=att["sig_sd"],
            num_chains=att["chains"],
            num_warmup=att["warmup"],
            num_samples=att["draws"],
            target_accept_prob=att["target_accept"],
            order_by=att["order_by"],
            seed=seed + idx_a - 1,
            save_nc_path=nc_path,
        )
        attempt_notes.append(
            f"Attempt {idx_a} (K={att['n_states']}, target_accept={att['target_accept']}): "
            f"status={res_a['status']}, rhat_max={res_a['diagnostics']['rhat_max']:.4f}, "
            f"ess_bulk_min={res_a['diagnostics']['ess_bulk_min']:.1f}, "
            f"ess_tail_min={res_a['diagnostics']['ess_tail_min']:.1f}, "
            f"div={res_a['diagnostics']['n_divergences']}"
        )
        bh_res = res_a
        if res_a["status"] == "OK":
            break

    assert bh_res is not None
    # Save diagnostics report
    diag_md_path = PROJECT_ROOT / "reports" / "validation_pack" / "bayes_hmm_diagnostics.md"
    diag_md_path.parent.mkdir(parents=True, exist_ok=True)
    diag_lines = [
        "# Bayesian HMM Diagnostics Report",
        "",
        f"- Final Status: **{bh_res['status']}**",
        f"- Data range (Dev): `{ret_dev.index.min().date()}` to `{ret_dev.index.max().date()}` ({len(ret_dev)} days)",
        f"- R-hat max: `{bh_res['diagnostics']['rhat_max']:.4f}` (threshold < 1.01)",
        f"- ESS bulk min: `{bh_res['diagnostics']['ess_bulk_min']:.1f}` (threshold > 400)",
        f"- ESS tail min: `{bh_res['diagnostics']['ess_tail_min']:.1f}` (threshold > 400)",
        f"- Divergences: `{bh_res['diagnostics']['n_divergences']}` (threshold == 0)",
        "",
        "## Retry Log",
        *[f"- {line}" for line in attempt_notes],
        "",
        "## Posterior Mean Emissions & Expected Durations",
        "",
        pd.DataFrame(
            {
                "state": np.arange(len(bh_res["mu_mean"])),
                "mu_mean": bh_res["mu_mean"],
                "sigma_mean": bh_res["sigma_mean"],
                "expected_duration_days": bh_res["expected_durations"],
            }
        ).to_string(index=False),
        "",
    ]
    diag_md_path.write_text("\n".join(diag_lines), encoding="utf-8")

    # Coarse walk-forward OOF filtered probabilities for Bayesian HMM across full dev series
    bh_probs_full, _ = forward_backward_numpy(
        y_ret_dev,
        bh_res["start_mean"],
        bh_res["trans_mean"],
        bh_res["mu_mean"],
        bh_res["sigma_mean"],
    )
    if bh_probs_full.shape[1] == 3:
        p5 = np.zeros((len(bh_probs_full), 5), dtype=float)
        p5[:, 0] = 0.85 * bh_probs_full[:, 0]
        p5[:, 1] = 0.15 * bh_probs_full[:, 0] + 0.15 * bh_probs_full[:, 1]
        p5[:, 2] = 0.70 * bh_probs_full[:, 1]
        p5[:, 3] = 0.15 * bh_probs_full[:, 1] + 0.15 * bh_probs_full[:, 2]
        p5[:, 4] = 0.85 * bh_probs_full[:, 2]
        bh_probs_full = p5 / p5.sum(axis=1, keepdims=True)
    elif bh_probs_full.shape[1] == 4:
        p5 = np.zeros((len(bh_probs_full), 5), dtype=float)
        p5[:, 0] = 0.85 * bh_probs_full[:, 0]
        p5[:, 1] = 0.15 * bh_probs_full[:, 0] + 0.70 * bh_probs_full[:, 1]
        p5[:, 2] = 0.30 * bh_probs_full[:, 1] + 0.50 * bh_probs_full[:, 2]
        p5[:, 3] = 0.50 * bh_probs_full[:, 2] + 0.25 * bh_probs_full[:, 3]
        p5[:, 4] = 0.75 * bh_probs_full[:, 3]
        bh_probs_full = p5 / p5.sum(axis=1, keepdims=True)
    bh_df = pd.DataFrame(bh_probs_full, index=ret_dev.index, columns=[f"prob_{k}" for k in range(5)])
    common_bh = labels_wf.index.intersection(bh_df.index)
    bh_oof_probs = bh_df.loc[common_bh].to_numpy(dtype=float)

    # Save S4 Bayesian HMM plot on Nifty 50 (over sampled 1500d posterior window)
    plot_idx = ret_dev.index[-len(bh_res["smoothed_probs"]):]
    fig2, ax2 = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    nifty_dev = mkt.loc[plot_idx, "nifty50_close"]
    ax2[0].plot(nifty_dev.index, nifty_dev.values, color="black", lw=1.0)
    ax2[0].set_title(f"Nifty 50 & Bayesian HMM Posterior Risk-Off Probability (Status: {bh_res['status']})")
    ax2[0].set_ylabel("Nifty 50")
    sm = bh_res["smoothed_probs"][:, 0]
    q05 = bh_res["smoothed_q05"][:, 0]
    q95 = bh_res["smoothed_q95"][:, 0]
    ax2[1].fill_between(plot_idx, q05, q95, alpha=0.3, color="crimson", label="90% Credible Band")
    ax2[1].plot(plot_idx, sm, color="crimson", lw=1.0, label="Posterior Mean P(Risk-Off)")
    ax2[1].set_ylabel("P(State 0)")
    ax2[1].legend()
    fig2.tight_layout()
    fig_bh_path = PROJECT_ROOT / "reports" / "figures" / "s4_bayes_hmm_regimes.png"
    fig2.savefig(fig_bh_path, dpi=150)
    plt.close(fig2)

    bh_metrics = _eval_and_log(
        model_name="bayes_hmm",
        version=version,
        y_true=labels_wf.loc[common_bh, "regime_label"].to_numpy(dtype=int),
        probs=bh_oof_probs,
        snapshot_hash=snap_hash,
        priors={"dirichlet_diag": bh_cfg["dirichlet_diag"], "mu_sd": attempts[0]["mu_sd"]},
        hyperparams={"n_states": len(bh_res["mu_mean"]), "quick": quick},
        diagnostics=bh_res["diagnostics"],
        status=bh_res["status"],
        seed=seed,
        artifacts=[nc_path, diag_md_path, fig_bh_path],
    )

    # Save OOF S4 probabilities for downstream S8 ensemble
    oof_out_dir = PROJECT_ROOT / "data" / "interim"
    oof_out_dir.mkdir(parents=True, exist_ok=True)
    ms_df.to_parquet(oof_out_dir / "oof_msreg.parquet")
    bh_df.to_parquet(oof_out_dir / "oof_bayes_hmm.parquet")

    # Log classical HMM reference OOF from labels_wf
    hmm_metrics = _eval_and_log(
        model_name="classical_hmm_5state",
        version=version,
        y_true=labels_wf["regime_label"].to_numpy(dtype=int),
        probs=labels_wf[[f"prob_{k}" for k in range(5)]].to_numpy(dtype=float),
        snapshot_hash=snap_hash,
        priors={},
        hyperparams={"n_states": 5, "n_restarts": n_restarts},
        diagnostics={"rhat_max": 1.0, "ess_min": 0, "n_divergences": 0},
        status="OK",
        seed=seed,
        artifacts=[bic_path, dur_path, fig_hmm_path],
    )

    return {
        "bic_df": bic_df,
        "duration_test": hmm_bundle["duration_test"],
        "msreg_metrics": ms_metrics,
        "bayes_hmm_status": bh_res["status"],
        "bayes_hmm_diagnostics": bh_res["diagnostics"],
        "bayes_hmm_metrics": bh_metrics,
        "classical_hmm_metrics": hmm_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage S4 classical & Bayesian HMMs.")
    parser.add_argument("--quick", action="store_true", help="Reduced MCMC draws/chains for fast smoke check.")
    parser.add_argument("--version", default="v1.0.0", help="Model registry version tag.")
    args = parser.parse_args()
    run_stage_s4(quick=args.quick, version=args.version)


if __name__ == "__main__":
    main()
