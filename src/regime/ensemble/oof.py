"""Out-of-fold probability alignment across heterogeneous ensemble members."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from regime.utils.config import PROJECT_ROOT

INTERIM_DIR = PROJECT_ROOT / "data" / "interim"

DEFAULT_MEMBER_FILES: dict[str, str] = {
    "classical_hmm": "oof_classical_hmm.parquet",
    "msreg": "oof_msreg.parquet",
    "bayes_hmm": "oof_bayes_hmm.parquet",
    "rsvar": "oof_rsvar.parquet",
    "bdl_deep_ensemble": "oof_bdl_deep_ensemble.parquet",
    "bdl_mc_dropout": "oof_bdl_mc_dropout.parquet",
    "foundation_chronos": "oof_foundation_chronos.parquet",
    "foundation_second": "oof_foundation_second.parquet",
}


def load_aligned_oof(
    labels_df: pd.DataFrame,
    member_files: dict[str, str] | None = None,
    interim_dir: Path | None = None,
) -> tuple[pd.DatetimeIndex, np.ndarray, dict[str, np.ndarray], list[str]]:
    """Load available OOF member probability files and align on the exact common date index.

    Returns
    -------
    tuple[pd.DatetimeIndex, np.ndarray, dict[str, np.ndarray], list[str]]
        ``(common_index, y_true, member_probs_dict, member_names)``
    """
    base_dir = interim_dir or INTERIM_DIR
    files = member_files or DEFAULT_MEMBER_FILES
    prob_cols = [f"prob_{k}" for k in range(5)]

    loaded: dict[str, pd.DataFrame] = {}
    for name, fname in files.items():
        p = base_dir / fname
        if p.exists():
            df = pd.read_parquet(p)
            if all(c in df.columns for c in prob_cols):
                loaded[name] = df[prob_cols].dropna()

    if not loaded:
        raise FileNotFoundError(f"No OOF member parquet files found in {base_dir}")

    common_idx = labels_df.index
    for df in loaded.values():
        common_idx = common_idx.intersection(df.index)
    common_idx = common_idx.sort_values()

    y_true = labels_df.loc[common_idx, "regime_label"].to_numpy(dtype=int)
    member_probs: dict[str, np.ndarray] = {}
    for name, df in loaded.items():
        arr = df.loc[common_idx, prob_cols].to_numpy(dtype=float)
        arr = np.clip(arr, 1e-12, 1.0)
        arr = arr / arr.sum(axis=1, keepdims=True)
        member_probs[name] = arr

    return common_idx, y_true, member_probs, list(member_probs.keys())
