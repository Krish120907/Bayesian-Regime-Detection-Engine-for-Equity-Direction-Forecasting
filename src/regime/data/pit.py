"""Point-in-time release lag enforcement."""

from __future__ import annotations

from typing import Any

import pandas as pd

from regime.utils.config import load_config
from regime.utils.logging import get_logger

logger = get_logger(__name__)


def apply_release_lags(
    df: pd.DataFrame,
    lags_cfg: dict[str, Any] | None = None,
    strict: bool = True,
) -> pd.DataFrame:
    """Shift columns by their declared NSE trading-day release lags in ``release_lags.yaml``.

    Parameters
    ----------
    df : pd.DataFrame
        Calendar-aligned market and macro DataFrame.
    lags_cfg : dict[str, Any] | None
        Loaded ``release_lags.yaml`` mapping.
    strict : bool
        If True, raises ``KeyError`` when any column in ``df`` is missing from ``lags_cfg['columns']``.

    Returns
    -------
    pd.DataFrame
        Point-in-time lagged DataFrame where row ``t`` contains only information available at ``t``.
    """
    cfg = lags_cfg or load_config("release_lags")
    col_lags: dict[str, int] = cfg.get("columns", {})
    default_lag = int(cfg.get("default_daily_lag", 0))

    missing = [c for c in df.columns if c not in col_lags]
    if missing and strict:
        raise KeyError(f"Columns missing from configs/release_lags.yaml: {missing}")

    out = df.copy()
    for col in out.columns:
        lag = int(col_lags.get(col, default_lag))
        if lag < 0:
            raise ValueError(f"Negative release lag ({lag}) forbidden for column {col}")
        if lag > 0:
            out[col] = out[col].shift(lag)
    return out
