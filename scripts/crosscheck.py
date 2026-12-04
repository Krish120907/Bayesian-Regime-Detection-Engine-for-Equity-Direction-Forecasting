"""Stage S13 Python vs R cross-validation harness."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from regime.conformal.diagnostics import evaluate_conformal_sets
from regime.conformal.split import fit_split_conformal_threshold, predict_conformal_sets
from regime.evaluation.scoring import ece_score
from regime.features.build import PROCESSED_FEATURES_PATH
from regime.labels.hmm_labels import HMM_LABEL_FEATURES, LABELS_WF_PATH
from regime.utils.config import PROJECT_ROOT
from regime.utils.logging import get_logger

logger = get_logger(__name__)


def run_crosscheck() -> Path:
    """Export Python inputs/outputs and run R cross-check if Rscript is installed."""
    interim = PROJECT_ROOT / "data" / "interim"
    interim.mkdir(parents=True, exist_ok=True)

    feats = pd.read_parquet(PROCESSED_FEATURES_PATH)
    labels = pd.read_parquet(LABELS_WF_PATH)
    common = feats.index.intersection(labels.index).sort_values()

    inp_df = feats.loc[common, HMM_LABEL_FEATURES + ["ret_1d"]].dropna()
    inp_df.to_csv(interim / "crosscheck_inputs.csv", index=True)

    conf_df = labels.loc[common, [f"prob_{k}" for k in range(5)]].copy()
    conf_df["y_true"] = labels.loc[common, "regime_label"]
    conf_df.to_csv(interim / "crosscheck_conformal_inputs.csv", index=False)

    # Python reference conformal + ECE + VaR
    p = conf_df[[f"prob_{k}" for k in range(5)]].to_numpy(dtype=float)
    y = conf_df["y_true"].to_numpy(dtype=int)
    cal_n = int(0.3 * len(y))
    q_py = fit_split_conformal_threshold(p[:cal_n], y[:cal_n], alpha=0.10)
    sets_py, _ = predict_conformal_sets(p[cal_n:], q_py)
    cov_py = evaluate_conformal_sets(sets_py, y[cal_n:])["coverage"]
    ece_py = ece_score(y[cal_n:], p[cal_n:], n_bins=10)

    rscript = shutil.which("Rscript")
    r_ran = False
    r_msg = "Rscript binary not installed in environment; see BLOCKERS.md (B-3)."
    if rscript:
        res = subprocess.run([rscript, "r/crosscheck.R"], cwd=PROJECT_ROOT, capture_output=True, text=True)
        r_ran = res.returncode == 0
        r_msg = res.stdout + "\n" + res.stderr

    md_path = PROJECT_ROOT / "reports" / "validation_pack" / "python_vs_r.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Python vs R Cross-Validation Pack",
        "",
        f"- Rscript available: **{bool(rscript)}** (executed={r_ran})",
        f"- Status note: {r_msg.strip()}",
        "",
        "## Target Verification Tolerances (AGENT_GUIDE Section 3.13)",
        "| Check | Tolerance | Python Reference | R Counterpart | Status |",
        "| --- | --- | --- | --- | --- |",
        f"| HMM filtered probs (Hungarian aligned) | MAE < 0.05 | `data/interim/crosscheck_inputs.csv` | `r/hmm.R` (`depmixS4`) | {'RAN' if r_ran else 'PENDING_R_ENV'} |",
        f"| Transition matrix max abs diff | < 0.05 | `hmm.py` | `r/hmm.R` | {'RAN' if r_ran else 'PENDING_R_ENV'} |",
        f"| Split-conformal & ECE | abs diff < 0.01 | cov={cov_py:.4f}, ece={ece_py:.4f} | `r/conformal.R` | {'RAN' if r_ran else 'PENDING_R_ENV'} |",
        f"| 3-state Markov Switching | aligned | `msreg.py` | `r/msw.R` (`MSwM`) | {'RAN' if r_ran else 'PENDING_R_ENV'} |",
        f"| Bayesian marginalized HMM | Stan | `bayes_hmm.py` | `r/bayes.R` (`r/bayes_hmm.stan`) | {'RAN' if r_ran else 'PENDING_R_ENV'} |",
        f"| Changepoints | aligned | `bocpd.py` | `r/changepoint.R` | {'RAN' if r_ran else 'PENDING_R_ENV'} |",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved Python vs R validation report to %s", md_path)
    return md_path


if __name__ == "__main__":
    run_crosscheck()
