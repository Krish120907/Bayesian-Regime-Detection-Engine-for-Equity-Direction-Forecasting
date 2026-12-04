"""Walk-forward 5-state Gaussian HMM label generator (strictly causal filtered evaluation labels)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp

from regime.evaluation.splits import walk_forward_splits
from regime.features.build import PROCESSED_FEATURES_PATH, WindowScaler
from regime.labels.mapping import apply_state_mapping, map_states_to_regimes
from regime.labels.stability import compute_label_flip_rate
from regime.utils.config import PROJECT_ROOT, load_config
from regime.utils.logging import get_logger

logger = get_logger(__name__)

LABELS_WF_PATH = PROJECT_ROOT / "data" / "processed" / "labels_wf.parquet"
LABEL_STABILITY_PATH = PROJECT_ROOT / "reports" / "tables" / "label_stability.csv"

HMM_LABEL_FEATURES = [
    "ret_21d",
    "rvol_21d",
    "vix_level",
    "drawdown_252d",
    "breadth_pct_above_50dma",
]


def forward_filter_gaussian_hmm(model: GaussianHMM, X: np.ndarray) -> np.ndarray:
    """Compute strictly forward-only filtered state probabilities P(s_t | x_{1:t}).

    Unlike ``hmmlearn.GaussianHMM.predict_proba`` (which runs forward-backward smoothing),
    this never uses observations after time ``t``.
    """
    framelogprob = model._compute_log_likelihood(X)
    n_samples, n_components = framelogprob.shape
    log_start = np.log(np.clip(model.startprob_, 1e-12, 1.0))
    log_trans = np.log(np.clip(model.transmat_, 1e-12, 1.0))

    filtered = np.zeros((n_samples, n_components), dtype=float)
    log_alpha = log_start + framelogprob[0]
    log_alpha -= logsumexp(log_alpha)
    filtered[0] = np.exp(log_alpha)

    for t in range(1, n_samples):
        # log_alpha_pred[j] = logsumexp_i (log_alpha[i] + log_trans[i, j])
        log_alpha = logsumexp(log_alpha[:, None] + log_trans, axis=0) + framelogprob[t]
        log_alpha -= logsumexp(log_alpha)
        filtered[t] = np.exp(log_alpha)

    return filtered


def fit_best_gaussian_hmm(
    X_scaled: np.ndarray,
    n_states: int = 5,
    n_restarts: int = 10,
    seed: int = 42,
    covariance_type: str = "diag",
) -> GaussianHMM:
    """Fit GaussianHMM over multiple random restarts and retain highest log-likelihood."""
    best_model: GaussianHMM | None = None
    best_ll = -np.inf
    for r in range(n_restarts):
        hmm = GaussianHMM(
            n_components=n_states,
            covariance_type=covariance_type,
            n_iter=250,
            tol=1e-4,
            random_state=seed + r,
            min_covar=1e-6,
        )
        try:
            hmm.fit(X_scaled)
            ll = float(hmm.score(X_scaled))
            if np.isfinite(ll) and ll > best_ll:
                best_ll = ll
                best_model = hmm
        except Exception:
            continue
    if best_model is None:
        raise RuntimeError("All GaussianHMM restarts failed to converge.")
    return best_model


def generate_walk_forward_labels(
    features_df: pd.DataFrame | None = None,
    n_restarts: int = 10,
    seed: int = 42,
    include_holdout: bool = False,
    save: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate strictly causal walk-forward regime labels and stability metrics.

    For each walk-forward fold ``w``:
    - Fit ``WindowScaler`` and 5-state ``GaussianHMM`` on ``train_slice`` only.
    - Map states to ``0..4`` ordinal regimes using in-window training signatures.
    - Filter on ``[train_start : test_end]`` forward-only and extract ``test_start : test_end`` OOF
      filtered probabilities + labels.
    """
    if features_df is None:
        features_df = pd.read_parquet(PROCESSED_FEATURES_PATH)

    eval_cfg = load_config("eval")
    feats = features_df[HMM_LABEL_FEATURES].copy()
    valid_mask = feats.notna().all(axis=1)
    feats_clean = feats.loc[valid_mask]

    wf_cfg = eval_cfg["splits"]["walk_forward"]
    folds, _ = walk_forward_splits(
        feats_clean.index,
        min_train_days=int(wf_cfg["min_train_days"]),
        step_days=int(wf_cfg["step_days"]),
        label_horizon=int(eval_cfg["splits"]["label_horizon"]),
        embargo_days=int(eval_cfg["splits"]["embargo_days"]),
        mode=str(wf_cfg["mode"]),
        holdout_months=int(eval_cfg["splits"]["holdout_months"]),
        include_holdout=include_holdout,
    )

    oof_frames: list[pd.DataFrame] = []
    stability_rows: list[dict[str, float | int | str]] = []
    prev_train_labels: np.ndarray | None = None

    for fold in folds:
        tr_idx = slice(fold.train_start, fold.train_end)
        # Note: for filtered nowcast evaluation labels we filter through test_end (no future info)
        full_upto_test = slice(fold.train_start, fold.test_end)

        scaler = WindowScaler()
        X_tr = scaler.fit_transform(feats_clean.iloc[tr_idx]).to_numpy(dtype=float)
        X_all = scaler.transform(feats_clean.iloc[full_upto_test]).to_numpy(dtype=float)

        model = fit_best_gaussian_hmm(X_tr, n_states=5, n_restarts=n_restarts, seed=seed)
        tr_filt_raw = forward_filter_gaussian_hmm(model, X_tr)
        tr_raw_states = np.argmax(tr_filt_raw, axis=1)
        mapping, _ = map_states_to_regimes(feats_clean.iloc[tr_idx], tr_raw_states, n_states=5)

        tr_mapped_labels = np.array([mapping[int(s)] for s in tr_raw_states], dtype=int)
        flip_rate = (
            compute_label_flip_rate(prev_train_labels, tr_mapped_labels[: len(prev_train_labels)])
            if prev_train_labels is not None
            else 0.0
        )
        prev_train_labels = tr_mapped_labels

        all_filt_raw = forward_filter_gaussian_hmm(model, X_all)
        all_filt = apply_state_mapping(all_filt_raw, mapping)

        test_offset = fold.test_start - fold.train_start
        test_probs = all_filt[test_offset:]
        test_dates = feats_clean.index[fold.test_start : fold.test_end]
        test_labels = np.argmax(test_probs, axis=1)

        fold_df = pd.DataFrame(
            {
                "fold_id": fold.fold_id,
                "regime_label": test_labels,
                "prob_0": test_probs[:, 0],
                "prob_1": test_probs[:, 1],
                "prob_2": test_probs[:, 2],
                "prob_3": test_probs[:, 3],
                "prob_4": test_probs[:, 4],
            },
            index=test_dates,
        )
        oof_frames.append(fold_df)
        stability_rows.append(
            {
                "fold_id": fold.fold_id,
                "train_end_date": str(feats_clean.index[fold.train_end - 1].date()),
                "test_start_date": str(test_dates.min().date()),
                "test_end_date": str(test_dates.max().date()),
                "flip_rate_vs_prev": round(flip_rate, 4),
            }
        )

    labels_df = pd.concat(oof_frames).sort_index()
    labels_df.index.name = "date"
    stab_df = pd.DataFrame(stability_rows)

    if save:
        LABELS_WF_PATH.parent.mkdir(parents=True, exist_ok=True)
        labels_df.to_parquet(LABELS_WF_PATH)
        LABEL_STABILITY_PATH.parent.mkdir(parents=True, exist_ok=True)
        stab_df.to_csv(LABEL_STABILITY_PATH, index=False)
        logger.info(
            "Saved %d OOF walk-forward labels (%s..%s), mean flip rate=%.3f",
            len(labels_df),
            labels_df.index.min().date(),
            labels_df.index.max().date(),
            float(stab_df["flip_rate_vs_prev"].mean()),
        )

    return labels_df, stab_df


def main() -> None:
    generate_walk_forward_labels(save=True)


if __name__ == "__main__":
    main()
