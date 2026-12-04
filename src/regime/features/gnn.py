"""Causal sector correlation graph features (deterministic fallback per Section 3.2)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from regime.features.breadth import SECTOR_AND_CAP_COLS
from regime.features.registry import REGISTRY


def _compute_graph_block(
    df: pd.DataFrame,
    window: int = 60,
    stride: int = 5,
    corr_threshold: float = 0.35,
) -> pd.DataFrame:
    cols = [c for c in SECTOR_AND_CAP_COLS if c in df.columns]
    rets = np.log(df[cols] / df[cols].shift(1)).to_numpy(dtype=float)
    n = len(df)

    density = np.full(n, np.nan, dtype=float)
    mean_w = np.full(n, np.nan, dtype=float)
    eig_cent = np.full(n, np.nan, dtype=float)
    alg_conn = np.full(n, np.nan, dtype=float)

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
        np.fill_diagonal(corr, 0.0)
        m = corr.shape[0]
        adj_pos = np.where(corr > corr_threshold, corr, 0.0)

        n_edges_possible = m * (m - 1) / 2.0
        active_edges = np.sum(adj_pos > 0.0) / 2.0
        density[i] = float(active_edges / n_edges_possible)
        upper = corr[np.triu_indices_from(corr, k=1)]
        mean_w[i] = float(np.mean(np.maximum(upper, 0.0)))

        # Normalized spectral radius of positive adjacency matrix
        eigvals_a = np.linalg.eigvalsh(adj_pos)
        eig_cent[i] = float(eigvals_a[-1] / max(1, m - 1))

        # Algebraic connectivity (Fiedler value of normalized Laplacian)
        deg = np.sum(adj_pos, axis=1)
        d_inv_sqrt = np.zeros_like(deg)
        pos_mask = deg > 1e-9
        d_inv_sqrt[pos_mask] = 1.0 / np.sqrt(deg[pos_mask])
        norm_adj = (d_inv_sqrt[:, None] * adj_pos) * d_inv_sqrt[None, :]
        lap = np.eye(m) - norm_adj
        eigvals_l = np.sort(np.linalg.eigvalsh(lap))
        alg_conn[i] = float(eigvals_l[1]) if len(eigvals_l) > 1 else 0.0

    out = pd.DataFrame(
        {
            "graph_density": density,
            "graph_mean_edge_weight": mean_w,
            "graph_spectral_radius": eig_cent,
            "graph_algebraic_connectivity": alg_conn,
        },
        index=df.index,
    )
    return out.ffill(limit=stride)


@REGISTRY.register(
    name="graph_density",
    group="graph",
    description="Density of sector correlation graph (edges with rolling 60d corr > 0.35)",
    economic_rationale="Measures systemic co-movement tightening across Indian equity sectors.",
    regime_informed="Risk-Off / Transitional",
    release_lag=0,
)
def feat_graph_density(df: pd.DataFrame) -> pd.Series:
    return _compute_graph_block(df)["graph_density"]


@REGISTRY.register(
    name="graph_mean_edge_weight",
    group="graph",
    description="Mean positive pairwise correlation across sector graph edges",
    economic_rationale="Spikes in crisis regimes when diversification breaks down.",
    regime_informed="Risk-Off vs Risk-On",
    release_lag=0,
)
def feat_graph_mean_edge_weight(df: pd.DataFrame) -> pd.Series:
    return _compute_graph_block(df)["graph_mean_edge_weight"]


@REGISTRY.register(
    name="graph_spectral_radius",
    group="graph",
    description="Normalized largest eigenvalue of sector correlation adjacency graph",
    economic_rationale="Dominant systemic coupling factor across NSE sectors.",
    regime_informed="Risk-Off / Late-Cycle",
    release_lag=0,
)
def feat_graph_spectral_radius(df: pd.DataFrame) -> pd.Series:
    return _compute_graph_block(df)["graph_spectral_radius"]


@REGISTRY.register(
    name="graph_algebraic_connectivity",
    group="graph",
    description="Fiedler eigenvalue of normalized sector graph Laplacian",
    economic_rationale="Measures how tightly coupled the least-connected sector cluster is to the market.",
    regime_informed="Transitional / Risk-Off",
    release_lag=0,
)
def feat_graph_algebraic_connectivity(df: pd.DataFrame) -> pd.Series:
    return _compute_graph_block(df)["graph_algebraic_connectivity"]
