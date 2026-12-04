"""Deterministic seed management across Python, NumPy, and optional DL backends."""

from __future__ import annotations

import os
import random

import numpy as np


def set_all_seeds(seed: int = 42) -> int:
    """Set deterministic seeds across standard library, NumPy, and optional ML frameworks.

    Parameters
    ----------
    seed : int
        Random seed to apply globally (default 42).

    Returns
    -------
    int
        The seed value applied.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(False)
    except ImportError:
        pass

    return seed
