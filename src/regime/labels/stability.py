"""State alignment and label-flip stability metrics across walk-forward refits."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def hungarian_align_states(
    centroids_ref: np.ndarray,
    centroids_cur: np.ndarray,
) -> dict[int, int]:
    """Match current state centroids to reference centroids via Hungarian assignment.

    Returns mapping ``{cur_idx: ref_idx}``.
    """
    diff = centroids_cur[:, None, :] - centroids_ref[None, :, :]
    cost = np.linalg.norm(diff, axis=-1)
    row_ind, col_ind = linear_sum_assignment(cost)
    return {int(r): int(c) for r, c in zip(row_ind, col_ind)}


def compute_label_flip_rate(prev_labels: np.ndarray, curr_labels: np.ndarray) -> float:
    """Fraction of overlapping dates whose assigned regime label changed after refit."""
    if len(prev_labels) == 0:
        return 0.0
    n = min(len(prev_labels), len(curr_labels))
    return float(np.mean(prev_labels[:n] != curr_labels[:n]))
