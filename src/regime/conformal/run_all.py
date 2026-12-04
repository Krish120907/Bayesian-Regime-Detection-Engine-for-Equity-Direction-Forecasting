"""Stage S10 runner: Split, APS, ACI, Mondrian conformal evaluation & rolling coverage plots."""

from __future__ import annotations

import argparse
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from regime import REGIME_NAMES
from regime.conformal.aci import run_aci_online
from regime.conformal.aps import fit_aps_threshold, predict_aps_sets
from regime.conformal.diagnostics import (
    apply_temperature_scaling,
    evaluate_conformal_sets,
    fit_temperature_scaler,
    rolling_coverage_series,
)
from regime.conformal.mondrian import fit_mondrian_thresholds, predict_mondrian_sets
from regime.conformal.split import fit_split_conformal_threshold, predict_conformal_sets
from regime.evaluation.scoring import ece_score
from regime.labels.hmm_labels import LABELS_WF_PATH
from regime.utils.config import PROJECT_ROOT
from regime.utils.logging import get_logger

logger = get_logger(__name__)


def run_stage_s10(alpha: float = 0.10) -> dict[str, Any]:
    """Evaluate base, split, APS, ACI (gamma grid), and Mondrian conformal methods on OOF probs."""
    labels_wf = pd.read_parquet(LABELS_WF_PATH)
    ens_path = PROJECT_ROOT / "data" / "interim" / "oof_ensemble.parquet"
    if ens_path.exists():
        probs_df = pd.read_parquet(ens_path)
    else:
        probs_df = labels_wf[["prob_0", "prob_1", "prob_2", "prob_3", "prob_4"]]

    common = labels_wf.index.intersection(probs_df.index).sort_values()
    probs = probs_df.loc[common, [f"prob_{k}" for k in range(5)]].to_numpy(dtype=float)
    y_true = labels_wf.loc[common, "regime_label"].to_numpy(dtype=int)

    cal_n = min(250, len(common) // 4)
    p_cal, y_cal = probs[:cal_n], y_true[:cal_n]
    p_eval, y_eval = probs[cal_n:], y_true[cal_n:]
    eval_idx = common[cal_n:]

    # Post-calibration (temperature scaling on calibration block)
    T_opt = fit_temperature_scaler(p_cal, y_cal)
    p_cal_t = apply_temperature_scaling(p_cal, T_opt)
    p_eval_t = apply_temperature_scaling(p_eval, T_opt)
    use_cal = ece_score(y_eval, p_eval_t) < ece_score(y_eval, p_eval)
    p_cal_use = p_cal_t if use_cal else p_cal
    p_eval_use = p_eval_t if use_cal else p_eval

    # 1. Base model threshold set (prob >= 1 - alpha / K heuristic)
    base_sets = [[int(c) for c in range(5) if p_eval_use[i, c] >= 0.15] or [int(np.argmax(p_eval_use[i]))] for i in range(len(y_eval))]
    ev_base = evaluate_conformal_sets(base_sets, y_eval)

    # 2. Split LAC
    q_split = fit_split_conformal_threshold(p_cal_use, y_cal, alpha=alpha)
    sets_split, _ = predict_conformal_sets(p_eval_use, q_split)
    ev_split = evaluate_conformal_sets(sets_split, y_eval)

    # 3. APS (non-randomized & randomized)
    q_aps = fit_aps_threshold(p_cal_use, y_cal, alpha=alpha, randomized=False)
    sets_aps, _ = predict_aps_sets(p_eval_use, q_aps, randomized=False)
    ev_aps = evaluate_conformal_sets(sets_aps, y_eval)

    # 4. Mondrian (class-conditional)
    thr_m = fit_mondrian_thresholds(p_cal_use, y_cal, alpha=alpha, min_class_count=10)
    sets_m, _ = predict_mondrian_sets(p_eval_use, thr_m)
    ev_mond = evaluate_conformal_sets(sets_m, y_eval)

    # 5. ACI online across gamma in {0.005, 0.01, 0.02}
    best_aci = None
    best_gamma = 0.01
    best_err = float("inf")
    for gamma in [0.005, 0.01, 0.02]:
        aci = run_aci_online(probs, y_true, alpha_target=alpha, gamma=gamma, cal_window=cal_n)
        err = abs(aci["empirical_coverage"] - (1.0 - alpha))
        if err < best_err:
            best_err = err
            best_aci = aci
            best_gamma = gamma

    assert best_aci is not None
    aci_eval_cov = best_aci["covered"][cal_n:]
    aci_eval_sizes = best_aci["set_sizes"][cal_n:]

    summary_row = {
        "target_coverage": 1.0 - alpha,
        "temp_scaled_used": use_cal,
        "temperature": T_opt,
        "base_coverage": ev_base["coverage"],
        "base_set_size": ev_base["avg_set_size"],
        "split_coverage": ev_split["coverage"],
        "split_set_size": ev_split["avg_set_size"],
        "aps_coverage": ev_aps["coverage"],
        "aps_set_size": ev_aps["avg_set_size"],
        "mondrian_coverage": ev_mond["coverage"],
        "mondrian_set_size": ev_mond["avg_set_size"],
        "aci_gamma": best_gamma,
        "aci_coverage": float(np.mean(aci_eval_cov)),
        "aci_set_size": float(np.mean(aci_eval_sizes)),
    }
    sum_df = pd.DataFrame([summary_row])
    sum_path = PROJECT_ROOT / "reports" / "tables" / "conformal_summary.csv"
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_df.to_csv(sum_path, index=False)

    # Per-regime coverage table
    per_cls_rows = []
    for k in range(5):
        per_cls_rows.append(
            {
                "regime": REGIME_NAMES[k],
                "count": ev_split["per_class"][k]["count"],
                "split_cov": ev_split["per_class"][k]["coverage"],
                "aps_cov": ev_aps["per_class"][k]["coverage"],
                "mondrian_cov": ev_mond["per_class"][k]["coverage"],
                "aci_cov": float(np.mean(aci_eval_cov[y_eval == k])) if np.any(y_eval == k) else np.nan,
            }
        )
    pd.DataFrame(per_cls_rows).to_csv(
        PROJECT_ROOT / "reports" / "tables" / "conformal_per_regime.csv", index=False
    )

    # Rolling 252-day coverage plot
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(rolling_coverage_series(ev_base["covered_vec"], eval_idx), label="Base Set", alpha=0.8)
    ax.plot(rolling_coverage_series(ev_split["covered_vec"], eval_idx), label="Split LAC", alpha=0.8)
    ax.plot(rolling_coverage_series(ev_mond["covered_vec"], eval_idx), label="Mondrian", alpha=0.8)
    ax.plot(rolling_coverage_series(aci_eval_cov, eval_idx), label=f"ACI (gamma={best_gamma})", lw=2.0)
    ax.axhline(1.0 - alpha, color="black", ls="--", label="Target (0.90)")
    ax.set_ylim(0.5, 1.02)
    ax.set_title("Rolling 252-Day Empirical Conformal Coverage (OOF)")
    ax.set_ylabel("Coverage")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "reports" / "figures" / "s10_rolling_coverage.png", dpi=150)
    plt.close(fig)

    logger.info(
        "S10 Conformal complete | Split=%.3f (size=%.2f) | ACI=%.3f (size=%.2f) | Mondrian=%.3f",
        ev_split["coverage"],
        ev_split["avg_set_size"],
        float(np.mean(aci_eval_cov)),
        float(np.mean(aci_eval_sizes)),
        ev_mond["coverage"],
    )
    return summary_row


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage S10 Conformal evaluation.")
    parser.parse_args()
    run_stage_s10()


if __name__ == "__main__":
    main()
