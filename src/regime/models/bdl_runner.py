"""Stage S6 runner: walk-forward Bayesian Deep Learning (MC Dropout, Variational BNN, Deep Ensemble) + SHAP."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap

from regime.data.pipeline import PROCESSED_MARKET_PATH
from regime.data.snapshot import compute_dataset_hash
from regime.evaluation.scoring import brier_score, ece_score, log_loss_score, rps_score
from regime.evaluation.skill import persistence_probs, skill_score
from regime.evaluation.splits import walk_forward_splits
from regime.features.build import PROCESSED_FEATURES_PATH, WindowScaler
from regime.labels.hmm_labels import LABELS_WF_PATH
from regime.models.bdl import (
    fit_deep_ensemble,
    fit_mc_dropout,
    fit_variational_bnn,
    predict_deep_ensemble,
    predict_mc_dropout,
    predict_variational_bnn,
)
from regime.utils.config import PROJECT_ROOT, load_config
from regime.utils.logging import get_logger
from regime.utils.mlflow_utils import log_model_run
from regime.utils.registry import register_model_version
from regime.utils.seeds import set_all_seeds

logger = get_logger(__name__)


def run_stage_s6(
    quick: bool = False,
    seed: int = 42,
    version: str = "v1.0.0",
) -> dict[str, Any]:
    """Run walk-forward BDL variants (MC Dropout, Variational BNN, Deep Ensemble) + SHAP."""
    set_all_seeds(seed)
    eval_cfg = load_config("eval")
    models_cfg = load_config("models")["bdl"]

    mkt = pd.read_parquet(PROCESSED_MARKET_PATH)
    feats = pd.read_parquet(PROCESSED_FEATURES_PATH)
    labels_wf = pd.read_parquet(LABELS_WF_PATH)
    snap_hash = compute_dataset_hash(mkt)

    common_idx = feats.index.intersection(labels_wf.index)
    X_raw = feats.loc[common_idx].copy()
    # Replace remaining early NaNs inside columns causally with 0 after WindowScaler
    y_now = labels_wf.loc[common_idx, "regime_label"].to_numpy(dtype=int)

    # Purged walk-forward over the OOF period (refit semi-annually: step=126 days to keep CPU fast & clean)
    wf_cfg = eval_cfg["splits"]["walk_forward"]
    folds, _ = walk_forward_splits(
        common_idx,
        min_train_days=504,
        step_days=126,
        label_horizon=int(eval_cfg["splits"]["label_horizon"]),
        embargo_days=int(eval_cfg["splits"]["embargo_days"]),
        mode="expanding",
        holdout_months=0,  # labels_wf already excludes the 15-month final holdout
        include_holdout=True,
    )

    feature_cols = list(X_raw.columns)
    oof_dates_list: list[pd.DatetimeIndex] = []
    oof_y_list: list[np.ndarray] = []

    variants = ("mc_dropout", "variational_bnn", "deep_ensemble")
    oof_probs: dict[str, list[np.ndarray]] = {v: [] for v in variants}
    oof_epistemic: dict[str, list[np.ndarray]] = {v: [] for v in variants}
    oof_aleatoric: dict[str, list[np.ndarray]] = {v: [] for v in variants}

    epochs = 15 if quick else int(models_cfg["epochs"])
    mc_samples = 40 if quick else int(models_cfg["mc_samples"])
    ens_size = 4 if quick else int(models_cfg["ensemble_size"])

    last_scaler: WindowScaler | None = None
    last_mc_model = None
    last_X_tr = None

    for fold in folds:
        tr_sl = slice(fold.train_start, fold.train_end)
        te_sl = slice(fold.test_start, fold.test_end)

        scaler = WindowScaler()
        X_tr = scaler.fit_transform(X_raw.iloc[tr_sl]).to_numpy(dtype=float)
        X_te = scaler.transform(X_raw.iloc[te_sl]).to_numpy(dtype=float)
        y_tr = y_now[tr_sl]
        y_te = y_now[te_sl]

        # (a) MC Dropout
        mc_mod = fit_mc_dropout(
            X_tr, y_tr,
            hidden_dims=tuple(models_cfg["hidden_dims"]),
            dropout=float(models_cfg["dropout_rate"]),
            epochs=epochs,
            batch_size=int(models_cfg["batch_size"]),
            lr=float(models_cfg["lr"]),
            val_frac=float(models_cfg["val_frac"]),
            seed=seed + fold.fold_id,
        )
        mc_pred = predict_mc_dropout(mc_mod, X_te, mc_samples=mc_samples, seed=seed + fold.fold_id)
        oof_probs["mc_dropout"].append(mc_pred["mean_probs"])
        oof_epistemic["mc_dropout"].append(mc_pred["epistemic"])
        oof_aleatoric["mc_dropout"].append(mc_pred["aleatoric"])

        # (b) Variational BNN
        vbnn = fit_variational_bnn(
            X_tr, y_tr,
            hidden_dims=tuple(models_cfg["hidden_dims"]),
            epochs=epochs,
            batch_size=int(models_cfg["batch_size"]),
            lr=2e-3,
            val_frac=float(models_cfg["val_frac"]),
            seed=seed + fold.fold_id,
        )
        vb_pred = predict_variational_bnn(vbnn, X_te, mc_samples=mc_samples, seed=seed + fold.fold_id)
        oof_probs["variational_bnn"].append(vb_pred["mean_probs"])
        oof_epistemic["variational_bnn"].append(vb_pred["epistemic"])
        oof_aleatoric["variational_bnn"].append(vb_pred["aleatoric"])

        # (c) Deep Ensemble
        ens = fit_deep_ensemble(
            X_tr, y_tr,
            n_members=ens_size,
            hidden_dims=tuple(models_cfg["hidden_dims"]),
            epochs=epochs,
            batch_size=int(models_cfg["batch_size"]),
            lr=float(models_cfg["lr"]),
            val_frac=float(models_cfg["val_frac"]),
            seed=seed + fold.fold_id,
        )
        ens_pred = predict_deep_ensemble(ens, X_te)
        oof_probs["deep_ensemble"].append(ens_pred["mean_probs"])
        oof_epistemic["deep_ensemble"].append(ens_pred["epistemic"])
        oof_aleatoric["deep_ensemble"].append(ens_pred["aleatoric"])

        oof_dates_list.append(common_idx[te_sl])
        oof_y_list.append(y_te)

        last_scaler = scaler
        last_mc_model = mc_mod
        last_X_tr = X_tr

    oof_idx = oof_dates_list[0].append(oof_dates_list[1:]) if len(oof_dates_list) > 1 else oof_dates_list[0]
    y_eval = np.concatenate(oof_y_list)
    p_pers = persistence_probs(y_eval, eps=0.01, n_classes=5)
    rps_pers = rps_score(y_eval, p_pers)

    summary_rows: list[dict[str, Any]] = []
    interim_dir = PROJECT_ROOT / "data" / "interim"
    interim_dir.mkdir(parents=True, exist_ok=True)

    for v in variants:
        probs_v = np.vstack(oof_probs[v])
        epi_v = np.concatenate(oof_epistemic[v])
        ale_v = np.concatenate(oof_aleatoric[v])

        metrics = {
            "rps": rps_score(y_eval, probs_v),
            "logloss": log_loss_score(y_eval, probs_v),
            "brier": brier_score(y_eval, probs_v),
            "ece": ece_score(y_eval, probs_v),
            "rps_skill_persistence": skill_score(rps_score(y_eval, probs_v), rps_pers),
            "mean_epistemic": float(np.mean(epi_v)),
            "mean_aleatoric": float(np.mean(ale_v)),
        }
        status = "OK" if metrics["rps_skill_persistence"] > 0.0 else "UNDERPERFORMED_PERSISTENCE"
        run_id = log_model_run(
            model_name=f"bdl_{v}",
            version=version,
            data_snapshot_hash=snap_hash,
            hyperparams={"epochs": epochs, "mc_samples": mc_samples, "ens_size": ens_size},
            metrics=metrics,
            seed=seed,
            stage="S6",
            config_tag="dev_oof",
            status=status,
        )
        try:
            register_model_version(
                model_name=f"bdl_{v}",
                version=version,
                data_snapshot_hash=snap_hash,
                hyperparams={"epochs": epochs, "mc_samples": mc_samples, "ens_size": ens_size},
                metrics=metrics,
                seed=seed,
                status=status,
                mlflow_run_id=run_id,
            )
        except FileExistsError:
            pass

        out_df = pd.DataFrame(
            {
                "prob_0": probs_v[:, 0],
                "prob_1": probs_v[:, 1],
                "prob_2": probs_v[:, 2],
                "prob_3": probs_v[:, 3],
                "prob_4": probs_v[:, 4],
                "epistemic": epi_v,
                "aleatoric": ale_v,
            },
            index=oof_idx,
        )
        out_df.to_parquet(interim_dir / f"oof_bdl_{v}.parquet")
        summary_rows.append({"model": v, **metrics, "status": status})

    summary_df = pd.DataFrame(summary_rows)
    summary_path = PROJECT_ROOT / "reports" / "tables" / "bdl_oof_comparison.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_path, index=False)

    # SHAP attributions on selected milestone dates (using last trained MC model in eval mode)
    if last_mc_model is not None and last_scaler is not None and last_X_tr is not None:
        import torch
        import torch.nn.functional as F

        rng = np.random.default_rng(seed)
        bg_idx = rng.choice(len(last_X_tr), size=min(100, len(last_X_tr)), replace=False)
        bg = last_X_tr[bg_idx]

        def _predict_fn(x_arr: np.ndarray) -> np.ndarray:
            last_mc_model.eval()
            with torch.no_grad():
                logits = last_mc_model(torch.tensor(x_arr, dtype=torch.float32))
                return F.softmax(logits, dim=-1).numpy()

        target_dates = ["2018-09-24", "2020-03-23", "2024-06-04"]
        sel_rows = []
        for dt in target_dates:
            pos = oof_idx.get_indexer([pd.Timestamp(dt)], method="nearest")[0]
            if pos >= 0:
                sel_rows.append((str(oof_idx[pos].date()), last_scaler.transform(X_raw.loc[[oof_idx[pos]]]).to_numpy(dtype=float)))
        # Add 6 random dates from OOF
        rand_pos = rng.choice(len(oof_idx), size=min(6, len(oof_idx)), replace=False)
        for p_i in rand_pos:
            dt_r = oof_idx[p_i]
            sel_rows.append((str(dt_r.date()), last_scaler.transform(X_raw.loc[[dt_r]]).to_numpy(dtype=float)))

        explainer = shap.KernelExplainer(_predict_fn, bg)
        shap_records = []
        for dt_str, x_row in sel_rows[:10]:
            sv = explainer.shap_values(x_row, nsamples=60, silent=True)
            probs_row = _predict_fn(x_row)[0]
            dom_k = int(np.argmax(probs_row))
            sv_k = np.asarray(sv[dom_k])[0] if isinstance(sv, list) else np.asarray(sv)[0, :, dom_k]
            top_idx = np.argsort(np.abs(sv_k))[::-1][:5]
            for rank, fi in enumerate(top_idx, start=1):
                shap_records.append(
                    {
                        "date": dt_str,
                        "dominant_regime": dom_k,
                        "rank": rank,
                        "feature": feature_cols[fi],
                        "shap_value": float(sv_k[fi]),
                    }
                )
        pd.DataFrame(shap_records).to_csv(
            PROJECT_ROOT / "reports" / "tables" / "bdl_shap_milestones.csv", index=False
        )

    return {"summary": summary_df}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage S6 Bayesian Deep Learning pipeline.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--version", default="v1.0.0")
    args = parser.parse_args()
    run_stage_s6(quick=args.quick, version=args.version)


if __name__ == "__main__":
    main()
