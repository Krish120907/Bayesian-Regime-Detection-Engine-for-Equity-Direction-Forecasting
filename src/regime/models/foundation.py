"""Time-series Foundation Model causal rolling-window embedding extractors (Chronos + Chronos-Bolt)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from regime.utils.config import PROJECT_ROOT
from regime.utils.logging import get_logger

logger = get_logger(__name__)

INTERIM_DIR = PROJECT_ROOT / "data" / "interim"


def extract_rolling_windows(
    series: np.ndarray,
    window: int = 252,
    stride: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract strictly causal rolling windows ending at indices i where i % stride == 0."""
    n = len(series)
    indices: list[int] = []
    windows: list[np.ndarray] = []
    for i in range(window - 1, n):
        if i % stride != 0:
            continue
        w = series[i - window + 1 : i + 1]
        if np.any(np.isnan(w)):
            w = np.nan_to_num(w, nan=0.0)
        indices.append(i)
        windows.append(w.astype(np.float32))
    if not windows:
        return np.array([], dtype=int), np.empty((0, window), dtype=np.float32)
    return np.asarray(indices, dtype=int), np.stack(windows, axis=0)


def ffill_stride_embeddings(
    stride_indices: np.ndarray,
    stride_embs: np.ndarray,
    total_len: int,
) -> np.ndarray:
    """Propagate stride-computed embeddings forward-only (causally) to daily resolution."""
    d = stride_embs.shape[1]
    daily = np.full((total_len, d), np.nan, dtype=np.float32)
    for pos, idx in enumerate(stride_indices):
        daily[idx] = stride_embs[pos]
    df = pd.DataFrame(daily).ffill()
    return df.to_numpy(dtype=np.float32)


def embed_with_chronos(
    series: np.ndarray,
    dates: pd.DatetimeIndex,
    model_id: str = "amazon/chronos-t5-small",
    window: int = 252,
    stride: int = 5,
    batch_size: int = 64,
    cache_prefix: str = "chronos_small",
    use_cache: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute and cache causal daily embeddings using Chronos encoder or Bolt quantile stats."""
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    npy_path = INTERIM_DIR / f"emb_{cache_prefix}.npy"
    manifest_path = INTERIM_DIR / f"emb_{cache_prefix}_manifest.json"

    if use_cache and npy_path.exists() and manifest_path.exists():
        emb = np.load(npy_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if len(emb) == len(dates):
            return emb, manifest

    stride_idx, windows = extract_rolling_windows(series, window=window, stride=stride)
    logger.info("Embedding %d windows with %s (window=%d, stride=%d)...", len(windows), model_id, window, stride)

    dev_map = "cuda" if torch.cuda.is_available() else "cpu"
    if "bolt" in model_id.lower():
        from chronos import ChronosBoltPipeline

        pipe = ChronosBoltPipeline.from_pretrained(model_id, device_map=dev_map, torch_dtype=torch.float32)
        feats_list: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(windows), batch_size):
                batch = torch.tensor(windows[start : start + batch_size], dtype=torch.float32)
                # Chronos-Bolt predicts quantiles (B, Q, H) over 21-day horizon
                q_pred = pipe.predict(batch, prediction_length=21).cpu().numpy()
                # Extract summary statistics across horizon & quantiles as compact 24-d representation
                q_mean = np.mean(q_pred, axis=2)                      # (B, 9)
                q_last = q_pred[:, :, -1]                             # (B, 9)
                spread = q_mean[:, -1] - q_mean[:, 0]                 # (B,)
                iqr = q_mean[:, 6] - q_mean[:, 2]                     # (B,)
                skew_proxy = (q_mean[:, -1] + q_mean[:, 0] - 2 * q_mean[:, 4]) / (np.abs(spread) + 1e-6)
                vol_fcst = np.std(q_pred[:, 4, :], axis=1)            # (B,)
                slope = q_pred[:, 4, -1] - q_pred[:, 4, 0]            # (B,)
                med = q_mean[:, 4]                                    # (B,)
                feat_b = np.column_stack([q_mean, q_last, spread, iqr, skew_proxy, vol_fcst, slope, med])
                feats_list.append(feat_b.astype(np.float32))
        stride_embs = np.vstack(feats_list)
    else:
        from chronos import ChronosPipeline

        pipe = ChronosPipeline.from_pretrained(model_id, device_map=dev_map, torch_dtype=torch.float32)
        embs_list: list[np.ndarray] = []
        n_batches = (len(windows) + batch_size - 1) // batch_size
        with torch.no_grad():
            for b_idx, start in enumerate(range(0, len(windows), batch_size), start=1):
                batch = torch.tensor(windows[start : start + batch_size], dtype=torch.float32)
                emb_b, _ = pipe.embed(batch)  # (B, seq_len, d_model)
                pooled = emb_b.mean(dim=1).cpu().numpy().astype(np.float32)
                embs_list.append(pooled)
                if b_idx % 10 == 0 or b_idx == n_batches:
                    logger.info("Embedded batch %d/%d (%s)", b_idx, n_batches, dev_map)
        stride_embs = np.vstack(embs_list)

    daily_emb = ffill_stride_embeddings(stride_idx, stride_embs, total_len=len(series))
    np.save(npy_path, daily_emb)
    manifest = {
        "model_id": model_id,
        "window": window,
        "stride": stride,
        "n_rows": int(len(dates)),
        "emb_dim": int(daily_emb.shape[1]),
        "date_start": str(dates.min().date()),
        "date_end": str(dates.max().date()),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return daily_emb, manifest
