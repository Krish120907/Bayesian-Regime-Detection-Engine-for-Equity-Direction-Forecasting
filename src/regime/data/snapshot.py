"""Canonical dataset hashing and snapshot manifest persistence."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from regime.utils.config import PROJECT_ROOT
from regime.utils.logging import get_logger

logger = get_logger(__name__)

SNAPSHOT_DIR = PROJECT_ROOT / "data" / "snapshots"


def compute_dataset_hash(df: pd.DataFrame) -> str:
    """Compute deterministic SHA-256 over canonical sorted Parquet/Arrow table bytes."""
    canonical = df.copy()
    canonical = canonical.reindex(sorted(canonical.columns), axis=1).sort_index()
    table = pa.Table.from_pandas(canonical, preserve_index=True)
    # Strip pandas schema metadata variations and write deterministic Arrow IPC buffer
    buf = pa.BufferOutputStream()
    with pa.ipc.new_stream(buf, table.schema) as writer:
        writer.write_table(table)
    raw_bytes = buf.getvalue().to_pybytes()
    return hashlib.sha256(raw_bytes).hexdigest()


def write_snapshot(
    df: pd.DataFrame,
    manifests: list[dict[str, Any]] | None = None,
    snapshot_dir: Path | None = None,
) -> tuple[str, Path]:
    """Write ``data/snapshots/<hash>.json`` and ``latest.json`` with lineage metadata."""
    out_dir = snapshot_dir or SNAPSHOT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    data_hash = compute_dataset_hash(df)

    payload = {
        "snapshot_hash": data_hash,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "date_start": str(df.index.min().date()),
        "date_end": str(df.index.max().date()),
        "columns": list(df.columns),
        "sources": manifests or [],
    }
    snap_path = out_dir / f"{data_hash}.json"
    snap_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    (out_dir / "latest.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    logger.info("Recorded data snapshot %s (%d rows x %d cols)", data_hash[:12], *df.shape)
    return data_hash, snap_path
