"""One-command 10-minute live demo runner: raw cache -> features -> contract -> overlay -> IC artefact."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from regime import REGIME_NAMES
from regime.backtest.ic_artefact import render_ic_artefact
from regime.backtest.overlay import compute_overlay_weights
from regime.data.pipeline import build_market_dataset
from regime.features.build import build_features
from regime.utils.config import PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live end-to-end demo call for a given date.")
    parser.add_argument("--date", default="2024-06-04", help="Target trading date YYYY-MM-DD")
    args = parser.parse_args()

    print(f"[1/5] Loading/verifying PIT market data from raw cache...")
    mkt, snap_hash = build_market_dataset(use_cache=True)
    print(f"      Snapshot hash: {snap_hash[:16]} | Rows: {len(mkt)}")

    print(f"[2/5] Computing 60 causal features...")
    feats = build_features(mkt, save=False)
    print(f"      Feature matrix shape: {feats.shape}")

    print(f"[3/5] Loading RegimeContract for {args.date}...")
    contracts_path = PROJECT_ROOT / "data" / "processed" / "daily_contracts.parquet"
    df = pd.read_parquet(contracts_path)
    df["dt"] = pd.to_datetime(df["date"])
    pos = (df["dt"] - pd.Timestamp(args.date)).abs().argmin()
    row = df.iloc[pos]
    call_date = str(row["date"])
    probs = [float(row[f"prob_{k}"]) for k in range(5)]
    cset = json.loads(row["conformal_set"])
    conv = float(row["conviction"])

    print(f"[4/5] Computing event-adjusted Kelly overlay weight...")
    ov = compute_overlay_weights(
        pd.DataFrame([probs]).to_numpy(),
        pd.Series([conv]).to_numpy(),
        pd.DatetimeIndex([pd.Timestamp(call_date)]),
    )
    weight = float(ov["weights"][0])

    print(f"[5/5] Rendering Investment Committee (IC) artefact...")
    art = render_ic_artefact(
        call_date=call_date,
        probs=probs,
        conformal_set=cset,
        conviction=conv,
        equity_weight=weight,
        data_snapshot_hash=snap_hash,
        epistemic=float(row["epistemic"]),
        aleatoric=float(row["aleatoric"]),
        health_flags=json.loads(row["health_flags"]),
        model_versions=json.loads(row["model_versions"]),
    )
    dom = max(range(5), key=lambda k: probs[k])
    print("\n=== LIVE REGIME CALL SUMMARY ===")
    print(f"Date             : {call_date}")
    print(f"Dominant Regime  : {REGIME_NAMES[dom]} (p={probs[dom]:.3f})")
    print(f"Conformal Set    : {[REGIME_NAMES[k] for k in cset]}")
    print(f"Conviction       : {conv:.3f}")
    print(f"Overlay Weight   : {weight:.1%}")
    print(f"IC Artefact      : {art}")


if __name__ == "__main__":
    main()
