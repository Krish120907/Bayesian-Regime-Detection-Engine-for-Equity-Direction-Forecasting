"""Stage S7 runner: Chronos + Chronos-Bolt embeddings, Bayesian heads, probes, and sample efficiency."""

from __future__ import annotations

import argparse
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from regime import REGIME_NAMES
from regime.data.pipeline import PROCESSED_MARKET_PATH
from regime.data.snapshot import compute_dataset_hash
from regime.evaluation.scoring import brier_score, ece_score, log_loss_score, rps_score
from regime.evaluation.skill import persistence_probs, skill_score
from regime.evaluation.splits import walk_forward_splits
from regime.features.build import PROCESSED_FEATURES_PATH, WindowScaler
from regime.labels.hmm_labels import LABELS_WF_PATH
from regime.models.bdl import fit_mc_dropout, predict_mc_dropout
from regime.models.foundation import embed_with_chronos
from regime.models.heads import evaluate_linear_probe, fit_pca_and_head
from regime.utils.config import PROJECT_ROOT, load_config
from regime.utils.logging import get_logger
from regime.utils.mlflow_utils import log_model_run
from regime.utils.registry import register_model_version
from regime.utils.seeds import set_all_seeds

logger = get_logger(__name__)


def run_stage_s7(
    quick: bool = False,
    seed: int = 42,
    version: str = "v1.0.0",
) -> dict[str, Any]:
    """Extract causal foundation embeddings, train walk-forward Bayesian heads, run diagnostics."""
    set_all_seeds(seed)
    eval_cfg = load_config("eval")

    mkt = pd.read_parquet(PROCESSED_MARKET_PATH)
    feats = pd.read_parquet(PROCESSED_FEATURES_PATH)
    labels_wf = pd.read_parquet(LABELS_WF_PATH)
    snap_hash = compute_dataset_hash(mkt)

    ret_1d = feats["ret_1d"].fillna(0.0).to_numpy(dtype=np.float32)
    stride = 10 if quick else 5

    # 1. Embed with Chronos-T5-Small (encoder hidden states) & Chronos-Bolt-Tiny (patch quantile stats)
    emb_chronos, man_chronos = embed_with_chronos(
        ret_1d,
        feats.index,
        model_id="amazon/chronos-t5-small",
        window=252,
        stride=stride,
        cache_prefix="chronos_small",
        use_cache=True,
    )
    emb_bolt, man_bolt = embed_with_chronos(
        ret_1d,
        feats.index,
        model_id="amazon/chronos-bolt-tiny",
        window=252,
        stride=stride,
        cache_prefix="chronos_bolt_tiny",
        use_cache=True,
    )

    emb_map = {
        "foundation_chronos": pd.DataFrame(emb_chronos, index=feats.index),
        "foundation_second": pd.DataFrame(emb_bolt, index=feats.index),
    }

    common_idx = feats.index.intersection(labels_wf.index)
    y_now = labels_wf.loc[common_idx, "regime_label"].to_numpy(dtype=int)

    folds, _ = walk_forward_splits(
        common_idx,
        min_train_days=504,
        step_days=126,
        label_horizon=int(eval_cfg["splits"]["label_horizon"]),
        embargo_days=int(eval_cfg["splits"]["embargo_days"]),
        mode="expanding",
        holdout_months=0,
        include_holdout=True,
    )

    epochs = 15 if quick else 30
    mc_samples = 30 if quick else 80
    interim_dir = PROJECT_ROOT / "data" / "interim"
    interim_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    for name, emb_df in emb_map.items():
        oof_p: list[np.ndarray] = []
        oof_epi: list[np.ndarray] = []
        oof_ale: list[np.ndarray] = []
        oof_dates: list[pd.DatetimeIndex] = []
        oof_y: list[np.ndarray] = []

        X_emb_all = emb_df.loc[common_idx].to_numpy(dtype=np.float32)
        for fold in folds:
            tr_sl = slice(fold.train_start, fold.train_end)
            te_sl = slice(fold.test_start, fold.test_end)
            res = fit_pca_and_head(
                X_emb_all[tr_sl],
                y_now[tr_sl],
                X_emb_all[te_sl],
                pca_dims=32,
                epochs=epochs,
                mc_samples=mc_samples,
                seed=seed + fold.fold_id,
            )
            oof_p.append(res["mean_probs"])
            oof_epi.append(res["epistemic"])
            oof_ale.append(res["aleatoric"])
            oof_dates.append(common_idx[te_sl])
            oof_y.append(y_now[te_sl])

        idx_out = oof_dates[0].append(oof_dates[1:]) if len(oof_dates) > 1 else oof_dates[0]
        probs_all = np.vstack(oof_p)
        epi_all = np.concatenate(oof_epi)
        ale_all = np.concatenate(oof_ale)
        y_eval = np.concatenate(oof_y)
        p_pers = persistence_probs(y_eval, eps=0.01, n_classes=5)

        metrics = {
            "rps": rps_score(y_eval, probs_all),
            "logloss": log_loss_score(y_eval, probs_all),
            "brier": brier_score(y_eval, probs_all),
            "ece": ece_score(y_eval, probs_all),
            "rps_skill_persistence": skill_score(rps_score(y_eval, probs_all), rps_score(y_eval, p_pers)),
            "mean_epistemic": float(np.mean(epi_all)),
            "mean_aleatoric": float(np.mean(ale_all)),
        }
        run_id = log_model_run(
            model_name=name,
            version=version,
            data_snapshot_hash=snap_hash,
            hyperparams={"pca_dims": 32, "stride": stride, "epochs": epochs},
            metrics=metrics,
            seed=seed,
            stage="S7",
            config_tag="dev_oof",
            status="OK",
        )
        try:
            register_model_version(
                model_name=name,
                version=version,
                data_snapshot_hash=snap_hash,
                hyperparams={"pca_dims": 32, "stride": stride},
                metrics=metrics,
                seed=seed,
                status="OK",
                mlflow_run_id=run_id,
            )
        except FileExistsError:
            pass

        pd.DataFrame(
            {
                "prob_0": probs_all[:, 0],
                "prob_1": probs_all[:, 1],
                "prob_2": probs_all[:, 2],
                "prob_3": probs_all[:, 3],
                "prob_4": probs_all[:, 4],
                "epistemic": epi_all,
                "aleatoric": ale_all,
            },
            index=idx_out,
        ).to_parquet(interim_dir / f"oof_{name}.parquet")
        summary_rows.append({"model": name, **metrics})

    # 2. Diagnostics: linear probes predicting realised vol & 63d return
    probe_rows = []
    split_p = int(0.7 * len(common_idx))
    y_rvol = feats.loc[common_idx, "rvol_21d"].fillna(0.0).to_numpy()
    y_ret63 = feats.loc[common_idx, "ret_63d"].fillna(0.0).to_numpy()
    for name, emb_df in emb_map.items():
        X_e = emb_df.loc[common_idx].to_numpy(dtype=np.float32)
        r2_vol = evaluate_linear_probe(X_e[:split_p], y_rvol[:split_p], X_e[split_p:], y_rvol[split_p:])
        r2_ret = evaluate_linear_probe(X_e[:split_p], y_ret63[:split_p], X_e[split_p:], y_ret63[split_p:])
        probe_rows.append({"model": name, "r2_rvol_21d": r2_vol, "r2_ret_63d": r2_ret})
    probe_df = pd.DataFrame(probe_rows)
    probe_df.to_csv(PROJECT_ROOT / "reports" / "tables" / "s7_linear_probes.csv", index=False)

    # PCA scatter of Chronos embeddings coloured by decoded regime
    X_chr_common = np.nan_to_num(emb_map["foundation_chronos"].loc[common_idx].to_numpy(dtype=float), nan=0.0)
    z2 = PCA(n_components=2, random_state=seed).fit_transform(X_chr_common)
    fig, ax = plt.subplots(figsize=(8, 6))
    for k_idx, r_name in enumerate(REGIME_NAMES):
        mask = y_now == k_idx
        ax.scatter(z2[mask, 0], z2[mask, 1], s=8, alpha=0.5, label=r_name)
    ax.set_title("Chronos-T5-Small Rolling 252d Embeddings PCA by Regime")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(markerscale=2)
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "reports" / "figures" / "s7_embedding_pca.png", dpi=150)
    plt.close(fig)

    # 3. Sample-efficiency study: {10, 25, 50, 100}% of train window, 3 seeds
    fractions = [0.10, 0.25, 0.50, 1.00]
    tr_end = int(0.75 * len(common_idx))
    te_start = tr_end + 31
    X_feat_full = feats.loc[common_idx]
    eff_rows = []
    for frac in fractions:
        chunk_len = max(60, int(frac * tr_end))
        tr_sub = slice(tr_end - chunk_len, tr_end)
        for s_i in range(3):
            cur_seed = seed + s_i
            # From-scratch BDL
            sc = WindowScaler()
            X_f_tr = sc.fit_transform(X_feat_full.iloc[tr_sub]).to_numpy(dtype=np.float32)
            X_f_te = sc.transform(X_feat_full.iloc[te_start:]).to_numpy(dtype=np.float32)
            m_bdl = fit_mc_dropout(X_f_tr, y_now[tr_sub], epochs=epochs, seed=cur_seed)
            p_bdl = predict_mc_dropout(m_bdl, X_f_te, mc_samples=30, seed=cur_seed)["mean_probs"]
            eff_rows.append({"model": "from_scratch_bdl", "fraction": frac, "seed": cur_seed, "rps": rps_score(y_now[te_start:], p_bdl)})

            # Foundation heads
            for name, emb_df in emb_map.items():
                X_e = emb_df.loc[common_idx].to_numpy(dtype=np.float32)
                res_h = fit_pca_and_head(X_e[tr_sub], y_now[tr_sub], X_e[te_start:], pca_dims=32, epochs=epochs, mc_samples=30, seed=cur_seed)
                eff_rows.append({"model": name, "fraction": frac, "seed": cur_seed, "rps": rps_score(y_now[te_start:], res_h["mean_probs"])})

    eff_df = pd.DataFrame(eff_rows)
    eff_df.to_csv(PROJECT_ROOT / "reports" / "tables" / "s7_sample_efficiency.csv", index=False)

    fig2, ax2 = plt.subplots(figsize=(8, 4.5))
    for m_name, grp in eff_df.groupby("model"):
        agg = grp.groupby("fraction")["rps"].agg(["mean", "std"])
        ax2.errorbar(agg.index * 100, agg["mean"], yerr=agg["std"], marker="o", capsize=4, label=m_name)
    ax2.set_xlabel("Training Window Fraction (%)")
    ax2.set_ylabel("Out-of-Sample RPS (lower is better)")
    ax2.set_title("Sample Efficiency: Foundation Hybrids vs From-Scratch BDL")
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(PROJECT_ROOT / "reports" / "figures" / "s7_sample_efficiency.png", dpi=150)
    plt.close(fig2)

    pd.DataFrame(summary_rows).to_csv(PROJECT_ROOT / "reports" / "tables" / "s7_foundation_oof.csv", index=False)
    return {"summary": summary_rows, "probes": probe_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage S7 Foundation Model pipeline.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--version", default="v1.0.0")
    args = parser.parse_args()
    run_stage_s7(quick=args.quick, version=args.version)


if __name__ == "__main__":
    main()
