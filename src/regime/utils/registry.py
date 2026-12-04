"""Immutable JSON model registry under ``registry/<model>/<version>.json``."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from regime.utils.config import PROJECT_ROOT
from regime.utils.mlflow_utils import get_git_commit

REGISTRY_ROOT = PROJECT_ROOT / "registry"


def register_model_version(
    model_name: str,
    version: str,
    data_snapshot_hash: str,
    priors: dict[str, Any] | None = None,
    hyperparams: dict[str, Any] | None = None,
    diagnostics: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    ensemble_weight: float | None = None,
    seed: int = 42,
    status: str = "OK",
    mlflow_run_id: str | None = None,
    artifact_paths: list[str] | None = None,
    registry_root: Path | None = None,
    git_commit: str | None = None,
) -> Path:
    """Write an immutable model version record to ``registry/<model>/<version>.json``.

    Raises
    ------
    FileExistsError
        If the version JSON already exists (records are immutable; bump version instead).
    """
    root = registry_root or REGISTRY_ROOT
    out_dir = root / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{version}.json"
    if out_path.exists():
        raise FileExistsError(
            f"Registry record already exists and is immutable: {out_path}. Bump version."
        )

    payload: dict[str, Any] = {
        "model_name": model_name,
        "version": version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_snapshot_hash": data_snapshot_hash,
        "git_commit": git_commit or get_git_commit(),
        "seed": seed,
        "status": status,
        "priors": priors or {},
        "hyperparams": hyperparams or {},
        "diagnostics": diagnostics or {},
        "metrics": metrics or {},
        "ensemble_weight": ensemble_weight,
        "mlflow_run_id": mlflow_run_id,
        "artifact_paths": artifact_paths or [],
    }
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, default=str)
    return out_path


def load_model_record(
    model_name: str,
    version: str,
    registry_root: Path | None = None,
) -> dict[str, Any]:
    """Read an immutable model record JSON from the registry."""
    root = registry_root or REGISTRY_ROOT
    path = root / model_name / f"{version}.json"
    if not path.exists():
        raise FileNotFoundError(f"Registry record not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)
