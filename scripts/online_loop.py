"""Stage S9 runner: BOCPD hazard tuning (2018/2020 hit lag + 2019 FP rate), PF, streaming & reconciliation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from regime.data.pipeline import PROCESSED_MARKET_PATH
from regime.features.build import PROCESSED_FEATURES_PATH
from regime.labels.hmm_labels import LABELS_WF_PATH
from regime.models.bayes_hmm import forward_backward_numpy
from regime.online.bocpd import OnlineBOCPD, run_bocpd_sequence
from regime.online.particle_filter import run_particle_filter
from regime.online.reconcile import calibrate_retrain_threshold, compute_reconciliation_gap
from regime.online.streaming import StreamingTransitionUpdater
from regime.utils.config import PROJECT_ROOT
from regime.utils.logging import get_logger
from regime.utils.mlflow_utils import append_experiment_log

logger = get_logger(__name__)


def _first_alarm_lag(
    dates: pd.DatetimeIndex,
    alarm_vec: np.ndarray,
    event_start: str,
    window_days: int = 25,
) -> float:
    mask = (dates >= pd.Timestamp(event_start)) & (dates <= pd.Timestamp(event_start) + pd.Timedelta(days=45))
    sub = alarm_vec[mask]
    if len(sub) == 0:
        return np.nan
    hits = np.where(sub[:window_days])[0]
    return float(hits[0]) if len(hits) > 0 else np.inf


def run_online_pipeline() -> dict[str, Any]:
    """Run BOCPD hazard grid, Particle Filter, streaming Dirichlet updater, and reconciliation."""
    feats = pd.read_parquet(PROCESSED_FEATURES_PATH)
    labels_wf = pd.read_parquet(LABELS_WF_PATH)

    # Standardize 2D BOCPD input (ret_1d, vix_chg_5d) causally using pre-2018 stats
    bocpd_cols = ["ret_1d", "vix_chg_5d"]
    df_b = feats[bocpd_cols].dropna().loc[:"2025-09-01"]
    pre_stats = df_b.loc[:"2017-12-31"]
    mu_ref = pre_stats.mean().to_numpy()
    sd_ref = pre_stats.std().replace(0.0, 1.0).to_numpy()
    X_b = np.clip((df_b.to_numpy(dtype=float) - mu_ref) / sd_ref, -6.0, 6.0)

    hazards = [1.0 / 50.0, 1.0 / 100.0, 1.0 / 150.0, 1.0 / 200.0, 1.0 / 350.0, 1.0 / 500.0]
    thresholds = [0.25, 0.35, 0.45]

    grid_rows = []
    idx_2019 = (df_b.index >= "2019-01-01") & (df_b.index <= "2019-12-31")
    for h in hazards:
        res_b = run_bocpd_sequence(X_b, hazard=h, max_run_length=300, alarm_run_window=5)
        for thr in thresholds:
            alarms = res_b["p_recent_cp"] > thr
            lag_ilfs = _first_alarm_lag(df_b.index, alarms, "2018-09-14")
            lag_covid = _first_alarm_lag(df_b.index, alarms, "2020-02-24")
            fp_2019 = float(np.sum(alarms[idx_2019]))
            valid_both = np.isfinite(lag_ilfs) and np.isfinite(lag_covid)
            score = (lag_ilfs if np.isfinite(lag_ilfs) else 50.0) + (lag_covid if np.isfinite(lag_covid) else 50.0) + 0.5 * fp_2019
            grid_rows.append(
                {
                    "hazard": h,
                    "hazard_inv": round(1.0 / h),
                    "alarm_threshold": thr,
                    "ilfs_2018_lag_days": lag_ilfs,
                    "covid_lag_days": lag_covid,
                    "fp_2019_per_year": fp_2019,
                    "both_detected": valid_both,
                    "selection_score": score,
                }
            )
            append_experiment_log(
                {
                    "stage": "S9",
                    "model_name": "bocpd_student_t",
                    "version": "v1.0.0",
                    "config_tag": f"h=1/{round(1/h)}_thr={thr}",
                    "status": "OK",
                    "notes": f"ilfs_lag={lag_ilfs}, covid_lag={lag_covid}, fp19={fp_2019}",
                }
            )

    grid_df = pd.DataFrame(grid_rows).sort_values("selection_score")
    grid_path = PROJECT_ROOT / "reports" / "tables" / "bocpd_hazard_tuning.csv"
    grid_path.parent.mkdir(parents=True, exist_ok=True)
    grid_df.to_csv(grid_path, index=False)

    best = grid_df.iloc[0]
    best_res = run_bocpd_sequence(X_b, hazard=float(best["hazard"]), max_run_length=300, alarm_run_window=5)

    # Save BOCPD timeline plot
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df_b.index, best_res["p_recent_cp"], lw=0.9, color="navy", label="P(run_length <= 5)")
    ax.axhline(float(best["alarm_threshold"]), color="crimson", ls="--", label=f"Threshold={best['alarm_threshold']}")
    for dt, lbl in [("2018-09-21", "IL&FS"), ("2020-03-02", "COVID"), ("2024-06-04", "2024 Election")]:
        ax.axvline(pd.Timestamp(dt), color="darkorange", ls=":", lw=1.2)
        ax.text(pd.Timestamp(dt), 0.9, f" {lbl}", fontsize=8, color="darkorange")
    ax.set_title(f"BOCPD Student-t Changepoint Probability (hazard=1/{int(best['hazard_inv'])})")
    ax.set_ylabel("P(recent changepoint)")
    ax.legend()
    fig.tight_layout()
    fig_path = PROJECT_ROOT / "reports" / "figures" / "s9_bocpd_timeline.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    # Vectorized Particle Filter + Streaming transition updater + Reconciliation gap demo
    ret_seq = feats["ret_1d"].dropna().loc[labels_wf.index].to_numpy(dtype=float)
    start_p = np.full(5, 0.2)
    trans_p = np.eye(5) * 0.90 + 0.025 * (1.0 - np.eye(5))
    mu_p = np.array([-0.015, -0.004, 0.0, 0.001, 0.002])
    sig_p = np.array([0.028, 0.018, 0.012, 0.009, 0.007])

    pf_res = run_particle_filter(ret_seq, start_p, trans_p, mu_p, sig_p, n_particles=6000, df=6.0, seed=42)
    exact_filt, _ = forward_backward_numpy(ret_seq, start_p, trans_p, mu_p, sig_p)

    # Stream last 5 days as a live replay demonstration
    updater = StreamingTransitionUpdater(n_states=5)
    for t in range(len(ret_seq) - 5):
        updater.update(pf_res["filtered_probs"][t])
    for t in range(len(ret_seq) - 5, len(ret_seq)):
        post_t = updater.update(pf_res["filtered_probs"][t])

    gap = compute_reconciliation_gap(pf_res["filtered_probs"], exact_filt, overlap_days=20)
    cal_gaps = [
        compute_reconciliation_gap(pf_res["filtered_probs"][i - 20 : i], exact_filt[i - 20 : i], overlap_days=20)
        for i in range(40, len(ret_seq), 20)
    ]
    retrain_thr = calibrate_retrain_threshold(np.asarray(cal_gaps))

    logger.info(
        "S9 Online complete | Best BOCPD h=1/%d thr=%.2f (ILFS lag=%.0f, COVID lag=%.0f, FP19=%.0f) | PF mean ESS=%.0f | Recon TVD=%.4f (thr=%.4f)",
        int(best["hazard_inv"]),
        float(best["alarm_threshold"]),
        float(best["ilfs_2018_lag_days"]),
        float(best["covid_lag_days"]),
        float(best["fp_2019_per_year"]),
        pf_res["mean_ess"],
        gap,
        retrain_thr,
    )
    return {
        "best_bocpd": best.to_dict(),
        "pf_mean_ess": pf_res["mean_ess"],
        "recon_gap": gap,
        "retrain_threshold": retrain_thr,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage S9 online inference loop.")
    parser.parse_args()
    run_online_pipeline()


if __name__ == "__main__":
    main()
