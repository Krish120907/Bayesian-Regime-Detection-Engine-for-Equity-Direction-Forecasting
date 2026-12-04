"""Feature pipeline builder and leak-free WindowScaler."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Import all feature modules so decorators register every feature
from regime.features import (  # noqa: F401
    breadth,
    capseg,
    flow,
    global_feat,
    gnn,
    macro,
    returns,
    tda,
    trend,
    vix,
    vol,
)
from regime.features.registry import REGISTRY
from regime.utils.config import PROJECT_ROOT, load_config
from regime.utils.logging import get_logger

logger = get_logger(__name__)

PROCESSED_FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features.parquet"
DEFAULT_MARKET_PATH = PROJECT_ROOT / "data" / "processed" / "market_daily.parquet"


class WindowScaler:
    """Standardizer fit strictly inside walk-forward training windows (zero leakage)."""

    def __init__(self, clip_z: float = 8.0) -> None:
        self.clip_z = clip_z
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.columns_: list[str] | None = None

    def fit(self, X: pd.DataFrame) -> "WindowScaler":
        self.columns_ = list(X.columns)
        arr = X.to_numpy(dtype=float)
        self.mean_ = np.nanmean(arr, axis=0)
        std = np.nanstd(arr, axis=0)
        self.std_ = np.where((std < 1e-8) | np.isnan(std), 1.0, std)
        self.mean_ = np.nan_to_num(self.mean_, nan=0.0)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.mean_ is None or self.std_ is None or self.columns_ is None:
            raise RuntimeError("WindowScaler must be fit before transform.")
        arr = X[self.columns_].to_numpy(dtype=float)
        z = (arr - self.mean_) / self.std_
        z = np.nan_to_num(z, nan=0.0)
        if self.clip_z is not None:
            z = np.clip(z, -self.clip_z, self.clip_z)
        return pd.DataFrame(z, index=X.index, columns=self.columns_)

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)


def build_features(
    market_df: pd.DataFrame | None = None,
    save: bool = True,
    out_path: Path | None = None,
) -> pd.DataFrame:
    """Compute all registered causal features from ``market_daily.parquet``.

    Parameters
    ----------
    market_df : pd.DataFrame | None
        Optional pre-loaded market DataFrame.
    save : bool
        If True, write ``data/processed/features.parquet`` and ``reports/tables/feature_registry.csv``.
    out_path : Path | None
        Override destination parquet path.

    Returns
    -------
    pd.DataFrame
        Feature matrix aligned to NSE trading sessions.
    """
    if market_df is None:
        market_df = pd.read_parquet(DEFAULT_MARKET_PATH)

    specs = REGISTRY.specs
    # Compute block features once per module for efficiency when building full matrix
    tda_block = tda._compute_tda_block(market_df)
    graph_block = gnn._compute_graph_block(market_df)

    cols: dict[str, pd.Series] = {}
    for name, spec in specs.items():
        if name in tda_block.columns:
            cols[name] = tda_block[name]
        elif name in graph_block.columns:
            cols[name] = graph_block[name]
        else:
            cols[name] = spec.fn(market_df)

    feat_df = pd.DataFrame(cols, index=market_df.index)
    feat_df.index.name = "date"

    if save:
        dest = out_path or PROCESSED_FEATURES_PATH
        dest.parent.mkdir(parents=True, exist_ok=True)
        feat_df.to_parquet(dest)
        REGISTRY.save_table()
        logger.info("Built %d features x %d rows -> %s", feat_df.shape[1], feat_df.shape[0], dest)

    return feat_df


def main() -> None:
    build_features(save=True)


if __name__ == "__main__":
    main()
