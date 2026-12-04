"""Bayesian model comparison via ArviZ WAIC and PSIS-LOO."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import arviz as az
import numpy as np
import pandas as pd


def _compute_waic_from_idata(idata: Any) -> tuple[float, float, float]:
    """Compute exact Watanabe-Akaike Information Criterion (elpd_waic, se_waic, p_waic)."""
    ll_da = idata.log_likelihood["y"]
    ll = ll_da.values.reshape(-1, ll_da.shape[-1])  # (S, N)
    # lppd_i = log(mean_s exp(ll_{s,i}))
    m = np.max(ll, axis=0, keepdims=True)
    lppd_i = m.ravel() + np.log(np.mean(np.exp(ll - m), axis=0))
    p_waic_i = np.var(ll, axis=0, ddof=1)
    elpd_i = lppd_i - p_waic_i
    elpd_waic = float(np.sum(elpd_i))
    p_waic = float(np.sum(p_waic_i))
    se_waic = float(np.sqrt(len(elpd_i) * np.var(elpd_i, ddof=1)))
    return elpd_waic, se_waic, p_waic


def compare_bayesian_models(
    model_nc_paths: dict[str, Path],
    out_csv: Path | None = None,
) -> pd.DataFrame:
    """Load ArviZ InferenceData files and compute PSIS-LOO & WAIC comparison table."""
    idatas: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    for name, path in model_nc_paths.items():
        if not path.exists():
            continue
        idata = az.from_netcdf(str(path))
        if "log_likelihood" not in idata:
            continue
        idatas[name] = idata
        loo_res = az.loo(idata)
        elpd_waic, se_waic, p_waic = _compute_waic_from_idata(idata)
        rows.append(
            {
                "model": name,
                "elpd_loo": float(loo_res.elpd),
                "se_loo": float(loo_res.se),
                "p_loo": float(loo_res.p),
                "elpd_waic": elpd_waic,
                "se_waic": se_waic,
                "p_waic": p_waic,
            }
        )

    df = pd.DataFrame(rows)
    if len(idatas) >= 2:
        try:
            comp = az.compare(idatas, ic="loo")
            weight_map = comp["weight"].to_dict()
            dse_map = comp["dse"].to_dict()
            df["dse"] = df["model"].map(dse_map)
            df["loo_weight"] = df["model"].map(weight_map)
        except Exception:
            df["dse"] = 0.0
            df["loo_weight"] = 1.0 / max(1, len(df))
    elif len(df) == 1:
        df["dse"] = 0.0
        df["loo_weight"] = 1.0

    if out_csv is not None and not df.empty:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df
