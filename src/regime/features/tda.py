"""Causal Topological Data Analysis (Vietoris-Rips H0 MST + H1 cycle energy) features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree

from regime.features.breadth import SECTOR_AND_CAP_COLS
from regime.features.registry import REGISTRY


def _compute_tda_block(df: pd.DataFrame, window: int = 60, stride: int = 5) -> pd.DataFrame:
    """Compute causal rolling correlation-distance Vietoris-Rips TDA summaries."""
    cols = [c for c in SECTOR_AND_CAP_COLS if c in df.columns]
    rets = np.log(df[cols] / df[cols].shift(1)).to_numpy(dtype=float)
    n = len(df)

    h0_tot = np.full(n, np.nan, dtype=float)
    h0_ent = np.full(n, np.nan, dtype=float)
    h0_max = np.full(n, np.nan, dtype=float)
    h1_loop = np.full(n, np.nan, dtype=float)

    for i in range(window - 1, n):
        if i % stride != 0:
            continue
        sub = rets[i - window + 1 : i + 1]
        valid_cols = np.sum(~np.isnan(sub), axis=0) >= 40
        if valid_cols.sum() < 4:
            continue
        sub_c = sub[:, valid_cols]
        row_mask = ~np.any(np.isnan(sub_c), axis=1)
        sub_c = sub_c[row_mask]
        if len(sub_c) < 30:
            continue

        corr = np.corrcoef(sub_c, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 1.0)
        dist = np.sqrt(np.clip(2.0 * (1.0 - corr), 0.0, 4.0))

        mst = minimum_spanning_tree(dist).toarray()
        edges = mst[mst > 0.0]
        if len(edges) == 0:
            continue

        tot = float(edges.sum())
        probs = edges / tot if tot > 0 else np.ones_like(edges) / len(edges)
        ent = float(-np.sum(probs * np.log(probs + 1e-12)))
        mx = float(edges.max())

        # Excess non-MST distance / triangle frustration as causal H1 loop energy proxy
        upper_all = dist[np.triu_indices_from(dist, k=1)]
        mean_all = float(np.mean(upper_all)) if len(upper_all) else 0.0
        loop_energy = float(max(0.0, mean_all - float(np.mean(edges))))

        h0_tot[i] = tot
        h0_ent[i] = ent
        h0_max[i] = mx
        h1_loop[i] = loop_energy

    out = pd.DataFrame(
        {
            "tda_h0_total_pers": h0_tot,
            "tda_h0_entropy": h0_ent,
            "tda_h0_max_lifetime": h0_max,
            "tda_h1_loop_energy": h1_loop,
        },
        index=df.index,
    )
    # Causal forward-fill within stride (strictly past-to-present)
    return out.ffill(limit=stride)


@REGISTRY.register(
    name="tda_h0_total_pers",
    group="tda",
    description="Vietoris-Rips H0 total persistence (MST length across sector correlation metric)",
    economic_rationale="Drops sharply during market crashes as cross-sector correlations approach 1.",
    regime_informed="Risk-Off / Post-Shock",
    release_lag=0,
)
def feat_tda_h0_total_pers(df: pd.DataFrame) -> pd.Series:
    return _compute_tda_block(df)["tda_h0_total_pers"]


@REGISTRY.register(
    name="tda_h0_entropy",
    group="tda",
    description="Persistence entropy of Vietoris-Rips H0 lifetimes",
    economic_rationale="Measures structural homogeneity vs multi-cluster sector dispersion.",
    regime_informed="Transitional / Late-Cycle",
    release_lag=0,
)
def feat_tda_h0_entropy(df: pd.DataFrame) -> pd.Series:
    return _compute_tda_block(df)["tda_h0_entropy"]


@REGISTRY.register(
    name="tda_h0_max_lifetime",
    group="tda",
    description="Maximum H0 persistence lifetime (longest MST bridge across sectors)",
    economic_rationale="Tracks the most decoupled sector cluster before systemic synchronisation.",
    regime_informed="Late-Cycle / Risk-Off",
    release_lag=0,
)
def feat_tda_h0_max_lifetime(df: pd.DataFrame) -> pd.Series:
    return _compute_tda_block(df)["tda_h0_max_lifetime"]


@REGISTRY.register(
    name="tda_h1_loop_energy",
    group="tda",
    description="Causal non-tree cycle energy proxy across sector correlation complex",
    economic_rationale="Captures cyclic sector rotation geometry beyond tree structure.",
    regime_informed="Transitional / Risk-On",
    release_lag=0,
)
def feat_tda_h1_loop_energy(df: pd.DataFrame) -> pd.Series:
    return _compute_tda_block(df)["tda_h1_loop_energy"]
