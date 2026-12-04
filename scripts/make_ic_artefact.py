"""CLI wrapper to generate an Investment Committee (IC) HTML artefact for any date."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from regime.backtest.ic_artefact import render_ic_artefact
from regime.utils.config import PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate IC call artefact for a date.")
    parser.add_argument("--date", required=True, help="Target date YYYY-MM-DD")
    args = parser.parse_args()

    contracts_path = PROJECT_ROOT / "data" / "processed" / "daily_contracts.parquet"
    df = pd.read_parquet(contracts_path)
    df["date_dt"] = pd.to_datetime(df["date"])
    pos = (df["date_dt"] - pd.Timestamp(args.date)).abs().argmin()
    row = df.iloc[pos]
    probs = [float(row[f"prob_{k}"]) for k in range(5)]
    cset = json.loads(row["conformal_set"])
    out = render_ic_artefact(
        call_date=str(row["date"]),
        probs=probs,
        conformal_set=cset,
        conviction=float(row["conviction"]),
        equity_weight=0.80,
        data_snapshot_hash=str(row["data_snapshot_hash"]),
        epistemic=float(row["epistemic"]),
        aleatoric=float(row["aleatoric"]),
        health_flags=json.loads(row["health_flags"]),
        model_versions=json.loads(row["model_versions"]),
    )
    print(f"Generated IC artefact: {out}")


if __name__ == "__main__":
    main()
