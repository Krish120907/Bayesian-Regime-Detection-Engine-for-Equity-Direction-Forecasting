"""Stage S8 runner: OOF alignment, BMA, Stacking, WAIC/LOO, Diebold-Mariano, and RegimeContract."""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from regime.conformal.aci import run_aci_online
from regime.conformal.diagnostics import apply_temperature_scaling, fit_temperature_scaler
from regime.data.pipeline import PROCESSED_MARKET_PATH
from regime.data.snapshot import compute_dataset_hash
from regime.ensemble.bma import compute_dynamic_bma_weights
from regime.ensemble.contract import HealthFlags, RegimeContract, contracts_to_parquet
from regime.ensemble.oof import load_aligned_oof
from regime.ensemble.selection import compare_bayesian_models
from regime.ensemble.stacking import expanding_stacking
from regime.evaluation.scoring import brier_score, ece_score, log_loss_score, rps_per_sample, rps_score
from regime.evaluation.skill import persistence_probs, skill_score
from regime.labels.hmm_labels import LABELS_WF_PATH
from regime.utils.config import PROJECT_ROOT
from regime.utils.logging import get_logger
from regime.utils.mlflow_utils import log_model_run
from regime.utils.registry import register_model_version

logger = get_logger(__name__)


def diebold_mariano_hac(loss_a: np.ndarray, loss_b: np.ndarray, lag: int = 5) -> tuple[float, float]:
    """Two-sided Diebold-Mariano test with Newey-West HAC variance on loss differential (a - b)."""
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    n = len(d)
    if n < 20:
        return 0.0, 1.0
    d_bar = float(np.mean(d))
    dc = d - d_bar
    gamma0 = float(np.dot(dc, dc) / n)
    var = gamma0
    for k in range(1, min(lag + 1, n)):
        w = 1.0 - k / (lag + 1.0)
        cov_k = float(np.dot(dc[k:], dc[:-k]) / n)
        var += 2.0 * w * cov_k
    var = max(var, 1e-12)
    dm_stat = d_bar / np.sqrt(var / n)
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(dm_stat))))
    return float(dm_stat), p_val


def run_stage_s8(version: str = "v1.0.0", seed: int = 42) -> dict[str, Any]:
    """Align OOF members, run BMA & expanding stacking, compare via DM & WAIC/LOO, emit contracts."""
    mkt = pd.read_parquet(PROCESSED_MARKET_PATH)
    labels_wf = pd.read_parquet(LABELS_WF_PATH)
    snap_hash = compute_dataset_hash(mkt)

    # Include classical_hmm OOF if not yet saved separately
    oof_hmm_path = PROJECT_ROOT / "data" / "interim" / "oof_classical_hmm.parquet"
    if not oof_hmm_path.exists():
        labels_wf[["prob_0", "prob_1", "prob_2", "prob_3", "prob_4"]].to_parquet(oof_hmm_path)

    common_idx, y_true, member_dict, member_names = load_aligned_oof(labels_wf)
    m_tensor = np.stack([member_dict[name] for name in member_names], axis=0)  # (M, N, K)

    # 1. Dynamic BMA & Expanding Stacking (strictly causal)
    w_bma, p_bma = compute_dynamic_bma_weights(m_tensor, y_true, halflife_days=126.0, min_weight=0.03)
    w_stk, p_stk = expanding_stacking(m_tensor, y_true, min_history=252, refit_step=63, objective="rps")

    # Post-calibration (temperature scaling on first 252 days calibration block if it improves ECE)
    cal_n = min(252, len(y_true) // 3)
    T_opt = fit_temperature_scaler(p_stk[:cal_n], y_true[:cal_n])
    p_stk_cal = apply_temperature_scaling(p_stk, T_opt)
    if ece_score(y_true[cal_n:], p_stk_cal[cal_n:]) < ece_score(y_true[cal_n:], p_stk[cal_n:]):
        p_ens_best = p_stk_cal
        ens_name = "ensemble_stacking_cal"
        w_best = w_stk
    else:
        p_ens_best = p_stk
        ens_name = "ensemble_stacking"
        w_best = w_stk

    # Choose between BMA and Stacking on post-warmup OOF RPS
    eval_sl = slice(cal_n, len(y_true))
    if rps_score(y_true[eval_sl], p_bma[eval_sl]) < rps_score(y_true[eval_sl], p_ens_best[eval_sl]):
        p_ens_best = p_bma
        ens_name = "ensemble_bma"
        w_best = w_bma

    # 2. Evaluate all members + ensembles
    p_pers = persistence_probs(y_true[eval_sl], eps=0.01, n_classes=5)
    rps_pers = rps_score(y_true[eval_sl], p_pers)

    rows = []
    best_member_name = ""
    best_member_rps = float("inf")
    for name, p_m in member_dict.items():
        r = rps_score(y_true[eval_sl], p_m[eval_sl])
        if r < best_member_rps:
            best_member_rps = r
            best_member_name = name
        rows.append(
            {
                "model": name,
                "rps": r,
                "logloss": log_loss_score(y_true[eval_sl], p_m[eval_sl]),
                "brier": brier_score(y_true[eval_sl], p_m[eval_sl]),
                "ece": ece_score(y_true[eval_sl], p_m[eval_sl]),
                "rps_skill_persistence": skill_score(r, rps_pers),
            }
        )

    for ename, ep in [("ensemble_bma", p_bma), ("ensemble_stacking", p_stk), ("ensemble_final", p_ens_best)]:
        r = rps_score(y_true[eval_sl], ep[eval_sl])
        dm_stat, dm_p = diebold_mariano_hac(
            rps_per_sample(y_true[eval_sl], ep[eval_sl]),
            rps_per_sample(y_true[eval_sl], member_dict[best_member_name][eval_sl]),
        )
        rows.append(
            {
                "model": ename,
                "rps": r,
                "logloss": log_loss_score(y_true[eval_sl], ep[eval_sl]),
                "brier": brier_score(y_true[eval_sl], ep[eval_sl]),
                "ece": ece_score(y_true[eval_sl], ep[eval_sl]),
                "rps_skill_persistence": skill_score(r, rps_pers),
                "dm_vs_best_member_stat": dm_stat,
                "dm_vs_best_member_pval": dm_p,
            }
        )

    comp_df = pd.DataFrame(rows).sort_values("rps")
    comp_path = PROJECT_ROOT / "reports" / "tables" / "ensemble_vs_members.csv"
    comp_path.parent.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(comp_path, index=False)

    # 3. Bayesian WAIC / PSIS-LOO comparison
    loo_df = compare_bayesian_models(
        {
            "bayes_hmm": PROJECT_ROOT / "models" / "artifacts" / "bayes_hmm.nc",
            "bayes_rsvar": PROJECT_ROOT / "models" / "artifacts" / "bayes_rsvar.nc",
        },
        out_csv=PROJECT_ROOT / "reports" / "tables" / "bayesian_waic_loo.csv",
    )

    # 4. Save ensemble OOF & emit Pydantic RegimeContracts
    ens_df = pd.DataFrame(
        {
            "prob_0": p_ens_best[:, 0],
            "prob_1": p_ens_best[:, 1],
            "prob_2": p_ens_best[:, 2],
            "prob_3": p_ens_best[:, 3],
            "prob_4": p_ens_best[:, 4],
        },
        index=common_idx,
    )
    ens_df.to_parquet(PROJECT_ROOT / "data" / "interim" / "oof_ensemble.parquet")

    aci_res = run_aci_online(p_ens_best, y_true, alpha_target=0.10, gamma=0.01, cal_window=250)
    # Epistemic disagreement across members (JS-style mutual info) & aleatoric entropy
    eps = 1e-12
    total_ent = -np.sum(p_ens_best * np.log(p_ens_best + eps), axis=1)
    mean_ent = np.sum(
        w_best * (-np.sum(m_tensor.transpose(1, 0, 2) * np.log(m_tensor.transpose(1, 0, 2) + eps), axis=2)),
        axis=1,
    )
    epi_vec = np.maximum(0.0, total_ent - mean_ent)

    contracts: list[RegimeContract] = []
    for t in range(len(common_idx)):
        dom_m_idx = int(np.argmax(w_best[t]))
        p_t = p_ens_best[t].tolist()
        cset = aci_res["sets"][t]
        lower = [max(0.0, float(p_t[k] - 0.05)) for k in range(5)]
        upper = [min(1.0, float(p_t[k] + 0.05)) for k in range(5)]
        contracts.append(
            RegimeContract(
                date=str(common_idx[t].date()),
                regime_probs=p_t,
                conformal_set=cset,
                conformal_lower=lower,
                conformal_upper=upper,
                dominant_model=member_names[dom_m_idx],
                dominant_weight=float(w_best[t, dom_m_idx]),
                epistemic=float(epi_vec[t]),
                aleatoric=float(mean_ent[t]),
                health_flags=HealthFlags(),
                model_versions={n: version for n in member_names},
                data_snapshot_hash=snap_hash,
                conviction=float(aci_res["convictions"][t]),
            )
        )
    contracts_to_parquet(contracts, PROJECT_ROOT / "data" / "processed" / "daily_contracts.parquet")

    final_metrics = {
        "rps": rps_score(y_true[eval_sl], p_ens_best[eval_sl]),
        "logloss": log_loss_score(y_true[eval_sl], p_ens_best[eval_sl]),
        "brier": brier_score(y_true[eval_sl], p_ens_best[eval_sl]),
        "ece": ece_score(y_true[eval_sl], p_ens_best[eval_sl]),
        "coverage": float(aci_res["empirical_coverage"]),
    }
    beats_best = final_metrics["rps"] <= best_member_rps
    status = "OK" if beats_best else "DIAGNOSTIC_FLAG_MEMBER_DOMINANT"
    log_model_run(
        model_name=ens_name,
        version=version,
        data_snapshot_hash=snap_hash,
        hyperparams={"n_members": len(member_names), "best_member": best_member_name},
        metrics=final_metrics,
        seed=seed,
        stage="S8",
        config_tag="oof_ensemble",
        status=status,
        artifacts=[comp_path],
    )

    return {"comparison": comp_df, "loo": loo_df, "beats_best_member": beats_best, "best_member": best_member_name}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage S8 Ensemble & Contract pipeline.")
    parser.add_argument("--version", default="v1.0.0")
    args = parser.parse_args()
    run_stage_s8(version=args.version)


if __name__ == "__main__":
    main()
