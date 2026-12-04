"""Purged K-Fold and expanding/rolling walk-forward splitters with holdout guard."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardFold:
    """Index slice bounds (inclusive/exclusive iloc positions) for one walk-forward step."""

    fold_id: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int


def split_holdout_boundary(index: pd.DatetimeIndex, holdout_months: int = 15) -> pd.Timestamp:
    """Return the first timestamp belonging to the reserved final holdout window."""
    end_date = pd.Timestamp(index.max())
    return end_date - pd.DateOffset(months=holdout_months)


def walk_forward_splits(
    index: pd.DatetimeIndex,
    min_train_days: int = 1512,
    step_days: int = 63,
    label_horizon: int = 21,
    embargo_days: int = 10,
    mode: str = "expanding",
    rolling_window_days: int | None = None,
    holdout_months: int = 15,
    include_holdout: bool = False,
) -> tuple[list[WalkForwardFold], slice]:
    """Generate purged walk-forward folds on development data plus the reserved holdout slice.

    Parameters
    ----------
    include_holdout : bool
        Must remain False during model selection/tuning; set True ONLY in Stage S11
        after ``freeze-v1`` tag.
    """
    n_total = len(index)
    holdout_dt = split_holdout_boundary(index, holdout_months=holdout_months)
    dev_end = int(np.searchsorted(index, holdout_dt, side="left"))
    holdout_slice = slice(dev_end, n_total)

    max_end = n_total if include_holdout else dev_end
    purge = label_horizon + embargo_days

    folds: list[WalkForwardFold] = []
    fold_id = 0
    cursor = min_train_days + purge
    while cursor < max_end:
        test_start = cursor
        test_end = min(cursor + step_days, max_end)
        train_end = test_start - purge
        if mode == "rolling" and rolling_window_days is not None:
            train_start = max(0, train_end - rolling_window_days)
        else:
            train_start = 0
        if train_end - train_start >= 252 and test_end > test_start:
            folds.append(
                WalkForwardFold(
                    fold_id=fold_id,
                    train_start=train_start,
                    train_end=train_end,
                    test_start=test_start,
                    test_end=test_end,
                )
            )
            fold_id += 1
        cursor = test_end

    return folds, holdout_slice


def purged_kfold_splits(
    n_samples: int,
    n_splits: int = 5,
    label_horizon: int = 21,
    embargo_days: int = 10,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Purged and embargoed contiguous K-Fold splits (Lopez de Prado)."""
    indices = np.arange(n_samples)
    fold_sizes = np.full(n_splits, n_samples // n_splits, dtype=int)
    fold_sizes[: n_samples % n_splits] += 1

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    current = 0
    for size in fold_sizes:
        test_start, test_end = current, current + size
        test_idx = indices[test_start:test_end]
        purge_left = max(0, test_start - label_horizon)
        embargo_right = min(n_samples, test_end + embargo_days)
        train_mask = np.ones(n_samples, dtype=bool)
        train_mask[purge_left:embargo_right] = False
        splits.append((indices[train_mask], test_idx))
        current = test_end
    return splits
