"""Gate G2 thin end-to-end runner: data -> features -> HMM -> split-conformal -> naive overlay -> IC artefact."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from regime import REGIME_NAMES
from regime.backtest.ic_artefact import render_ic_artefact
from regime.conformal.split import fit_split_conformal_threshold, predict_conformal_sets
from regime.data.pipeline import PROCESSED_MARKET_PATH, build_market_dataset
from regime.data.snapshot import compute_dataset_hash
from regime.evaluation.scoring import ece_score, log_loss_score, rps_score
from regime.features.build import PROCESSED_FEATURES_PATH, WindowScaler, build_features
from regime.labels.hmm_labels import HMM_LABEL_FEATURES, fit_best_gaussian_hmm, forward_filter_gaussian_hmm
from regime.labels.mapping import apply_state_mapping, map_states_to_regimes
from regime.utils.config import PROJECT_ROOT
from regime.utils.logging import get_logger
from regime.utils.seeds import set_all_seeds

logger = get_logger(__name__)


def run_pipeline(quick: bool = True, seed: int = 42) -> dict[str, object]:
    """Run thin end-to-end pipeline (Gate G2) on reduced or full dataset in <15 minutes."""
    t0 = time.time()
    set_all_seeds(seed)

    # 1. Data (rebuild from cache if present, else fetch)
    if PROCESSED_MARKET_PATH.exists():
        mkt = pd.read_parquet(PROCESSED_MARKET_PATH)
        snap_hash = compute_dataset_hash(mkt)
    else:
        mkt, snap_hash = build_market_dataset(use_cache=False)

    # 2. Features
    if PROCESSED_FEATURES_PATH.exists():
        feats = pd.read_parquet(PROCESSED_FEATURES_PATH)
    else:
        feats = build_features(mkt, save=True)

    if quick:
        # Reduced dev slice: 2014-01-01 to 2024-06-30 (never touching final 15m holdout)
        mkt_sub = mkt.loc["2014-01-01":"2024-06-30"]
        feats_sub = feats.loc[mkt_sub.index, HMM_LABEL_FEATURES].dropna()
    else:
        feats_sub = feats[HMM_LABEL_FEATURES].dropna()

    # 3. Train / Cal / Test split (chronological 60% / 20% / 20%)
    n = len(feats_sub)
    i_tr = int(0.60 * n)
    i_cal = int(0.80 * n)

    scaler = WindowScaler()
    X_tr = scaler.fit_transform(feats_sub.iloc[:i_tr]).to_numpy(dtype=float)
    X_all = scaler.transform(feats_sub).to_numpy(dtype=float)

    hmm = fit_best_gaussian_hmm(X_tr, n_states=5, n_restarts=5 if quick else 15, seed=seed)
    tr_filt = forward_filter_gaussian_hmm(hmm, X_tr)
    mapping, _ = map_states_to_regimes(feats_sub.iloc[:i_tr], np.argmax(tr_filt, axis=1), n_states=5)

    all_probs = apply_state_mapping(forward_filter_gaussian_hmm(hmm, X_all), mapping)
    all_labels = np.argmax(all_probs, axis=1)

    # 4. Split conformal on contiguous calibration block -> evaluate on test block
    q_hat = fit_split_conformal_threshold(all_probs[i_tr:i_cal], all_labels[i_tr:i_cal], alpha=0.10)
    csets, convictions = predict_conformal_sets(all_probs[i_cal:], q_hat=q_hat)
    test_y = all_labels[i_cal:]
    cov = float(np.mean([int(test_y[i] in csets[i]) for i in range(len(test_y))]))

    # 5. Naive allocation overlay: base 80% equity + tilt [-10%, +10%] scaled by regime & conviction
    regime_scores = np.array([-1.0, -0.3, 0.0, 0.4, 1.0])
    expected_tilt = all_probs[i_cal:] @ regime_scores
    weights = np.clip(0.80 + 0.10 * expected_tilt * convictions, 0.0, 1.0)
    nifty_ret = np.log(mkt.loc[feats_sub.index[i_cal:], "nifty50_close"] / mkt.loc[feats_sub.index[i_cal:], "nifty50_close"].shift(1)).fillna(0.0).to_numpy()
    strat_ret = np.roll(weights, 1) * nifty_ret
    strat_ret[0] = 0.0
    sharpe = float(np.mean(strat_ret) / max(np.std(strat_ret), 1e-9) * np.sqrt(252.0))

    # 6. One IC artefact for the final test date
    last_idx = -1
    call_date = str(feats_sub.index[i_cal:][last_idx].date())
    z_last = X_all[last_idx]
    top_k = np.argsort(np.abs(z_last))[::-1][:5]
    drivers = [f"{HMM_LABEL_FEATURES[j]}: z={z_last[j]:+.2f}" for j in top_k]

    art_path = render_ic_artefact(
        call_date=call_date,
        probs=all_probs[i_cal:][last_idx].tolist(),
        conformal_set=csets[last_idx],
        conviction=float(convictions[last_idx]),
        equity_weight=float(weights[last_idx]),
        data_snapshot_hash=snap_hash,
        drivers=drivers,
        out_path=PROJECT_ROOT / "reports" / "validation_pack" / f"ic_artefact_g2_{call_date}.html",
    )

    rps = rps_score(test_y, all_probs[i_cal:])
    ll = log_loss_score(test_y, all_probs[i_cal:])
    ece = ece_score(test_y, all_probs[i_cal:])
    elapsed = time.time() - t0
    logger.info(
        "Gate G2 complete in %.2fs | RPS=%.4f | LogLoss=%.4f | ECE=%.4f | Cov=%.3f | Sharpe=%.2f | Artefact=%s",
        elapsed,
        rps,
        ll,
        ece,
        cov,
        sharpe,
        art_path,
    )
    return {
        "elapsed_sec": elapsed,
        "rps": rps,
        "logloss": ll,
        "ece": ece,
        "coverage": cov,
        "sharpe": sharpe,
        "ic_artefact_path": str(art_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gate G2 end-to-end pipeline.")
    parser.add_argument("--quick", action="store_true", help="Run reduced quick smoke pipeline.")
    args = parser.parse_args()
    run_pipeline(quick=args.quick)


if __name__ == "__main__":
    main()
