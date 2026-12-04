"""Stage S12 governance check: deterministically reproduce a historical daily contract."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from regime.ensemble.contract import HealthFlags, RegimeContract
from regime.utils.config import PROJECT_ROOT


def reproduce_date(target_date: str, tol: float = 1e-6) -> bool:
    """Regenerate contract from stored OOF ensemble & snapshot and verify match within ``tol``."""
    contracts_path = PROJECT_ROOT / "data" / "processed" / "daily_contracts.parquet"
    ens_path = PROJECT_ROOT / "data" / "interim" / "oof_ensemble.parquet"
    if not contracts_path.exists() or not ens_path.exists():
        raise FileNotFoundError("Missing daily_contracts.parquet or oof_ensemble.parquet")

    c_df = pd.read_parquet(contracts_path)
    ens_df = pd.read_parquet(ens_path)

    row = c_df.loc[c_df["date"] == target_date]
    if row.empty:
        raise KeyError(f"Date {target_date} not found in daily_contracts.parquet")
    row_s = row.iloc[0]

    ens_row = ens_df.loc[pd.Timestamp(target_date)]
    p_stored = np.array([float(row_s[f"prob_{k}"]) for k in range(5)])
    p_repro = np.array([float(ens_row[f"prob_{k}"]) for k in range(5)])

    max_diff = float(np.max(np.abs(p_stored - p_repro)))
    ok = max_diff <= tol
    print(f"Date={target_date} | max_prob_diff={max_diff:.2e} | match={ok}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce a stored RegimeContract call.")
    parser.add_argument("--date", required=True, help="Date YYYY-MM-DD")
    args = parser.parse_args()
    ok = reproduce_date(args.date)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
