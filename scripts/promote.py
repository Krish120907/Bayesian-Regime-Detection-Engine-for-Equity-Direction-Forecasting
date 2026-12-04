"""Champion-challenger promotion gate (promotes only if challenger beats incumbent on RPS)."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from regime.ensemble.run_all import diebold_mariano_hac
from regime.evaluation.scoring import rps_per_sample, rps_score
from regime.labels.hmm_labels import LABELS_WF_PATH
from regime.utils.config import PROJECT_ROOT


def evaluate_promotion(incumbent_oof: str, challenger_oof: str, alpha: float = 0.05) -> dict[str, object]:
    labels_wf = pd.read_parquet(LABELS_WF_PATH)
    inc = pd.read_parquet(incumbent_oof)
    cha = pd.read_parquet(challenger_oof)

    common = labels_wf.index.intersection(inc.index).intersection(cha.index).sort_values()
    y = labels_wf.loc[common, "regime_label"].to_numpy(dtype=int)
    cols = [f"prob_{k}" for k in range(5)]
    p_inc = inc.loc[common, cols].to_numpy(dtype=float)
    p_cha = cha.loc[common, cols].to_numpy(dtype=float)

    rps_inc = rps_score(y, p_inc)
    rps_cha = rps_score(y, p_cha)
    dm_stat, p_val = diebold_mariano_hac(rps_per_sample(y, p_cha), rps_per_sample(y, p_inc))
    promote = (rps_cha < rps_inc) and (dm_stat < 0) and (p_val < alpha)
    return {
        "rps_incumbent": rps_inc,
        "rps_challenger": rps_cha,
        "dm_stat": dm_stat,
        "p_value": p_val,
        "promote": promote,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Champion-challenger promotion check.")
    parser.add_argument("--incumbent", required=True)
    parser.add_argument("--challenger", required=True)
    args = parser.parse_args()
    res = evaluate_promotion(args.incumbent, args.challenger)
    print(res)


if __name__ == "__main__":
    main()
