"""MLflow experiment logging and experiment_log.csv tracking."""

from __future__ import annotations

import csv
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from regime.utils.config import PROJECT_ROOT
from regime.utils.logging import get_logger

logger = get_logger(__name__)

EXPERIMENT_LOG_PATH = PROJECT_ROOT / "reports" / "tables" / "experiment_log.csv"
EXPERIMENT_LOG_FIELDS = [
    "timestamp_utc",
    "stage",
    "model_name",
    "version",
    "config_tag",
    "seed",
    "data_snapshot_hash",
    "git_commit",
    "rhat_max",
    "ess_min",
    "n_divergences",
    "rps",
    "logloss",
    "brier",
    "ece",
    "coverage",
    "sharpe",
    "status",
    "mlflow_run_id",
    "notes",
]


def get_git_commit() -> str:
    """Return current HEAD short commit hash, or ``'uncommitted'`` if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"


def _flatten_dict(d: dict[str, Any], prefix: str = "") -> dict[str, str | float | int]:
    flat: dict[str, str | float | int] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            flat.update(_flatten_dict(v, prefix=key))
        elif isinstance(v, (int, float, bool, str)):
            flat[key] = int(v) if isinstance(v, bool) else v
        else:
            flat[key] = json.dumps(v, default=str)
    return flat


def append_experiment_log(row: dict[str, Any], log_path: Path | None = None) -> Path:
    """Append one trial row to ``reports/tables/experiment_log.csv``.

    Used for audit lineage and Bailey-Lopez de Prado Deflated Sharpe (n_trials).
    """
    path = log_path or EXPERIMENT_LOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0

    record = {field: row.get(field, "") for field in EXPERIMENT_LOG_FIELDS}
    if not record["timestamp_utc"]:
        record["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    if not record["git_commit"]:
        record["git_commit"] = get_git_commit()

    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=EXPERIMENT_LOG_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(record)
    return path


def log_model_run(
    model_name: str,
    version: str,
    data_snapshot_hash: str,
    priors: dict[str, Any] | None = None,
    hyperparams: dict[str, Any] | None = None,
    diagnostics: dict[str, float | int | None] | None = None,
    metrics: dict[str, float | None] | None = None,
    ensemble_weight: float | None = None,
    seed: int = 42,
    stage: str = "unknown",
    config_tag: str = "",
    status: str = "OK",
    notes: str = "",
    experiment_name: str = "regime-engine",
    tracking_uri: str | None = None,
    artifacts: list[str | Path] | None = None,
    git_commit: str | None = None,
) -> str:
    """Log a model run to MLflow using the standardized schema and append to experiment_log.csv.

    Parameters
    ----------
    model_name, version, data_snapshot_hash : str
        Model identifier, semantic/date version, and SHA-256 snapshot hash.
    priors, hyperparams : dict | None
        Prior and hyperparameter dictionaries.
    diagnostics : dict | None
        Expected keys: ``rhat_max``, ``ess_min``, ``n_divergences``.
    metrics : dict | None
        Expected keys: ``rps``, ``logloss``, ``brier``, ``ece``, ``coverage``.
    ensemble_weight : float | None
        Assigned ensemble weight if applicable.
    seed : int
        Random seed used for the run.

    Returns
    -------
    str
        MLflow run ID.
    """
    import mlflow

    uri = (
        tracking_uri
        or os.environ.get("MLFLOW_TRACKING_URI")
        or f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
    )
    if uri.startswith("file:"):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)

    commit = git_commit or get_git_commit()
    priors = priors or {}
    hyperparams = hyperparams or {}
    diagnostics = diagnostics or {}
    metrics = metrics or {}

    with mlflow.start_run(run_name=f"{model_name}:{version}") as run:
        mlflow.set_tags(
            {
                "model_name": model_name,
                "version": version,
                "data_snapshot_hash": data_snapshot_hash,
                "git_commit": commit,
                "stage": stage,
                "status": status,
                "config_tag": config_tag,
            }
        )
        mlflow.log_params(
            {
                "seed": seed,
                "data_snapshot_hash": data_snapshot_hash,
                "git_commit": commit,
                **_flatten_dict(priors, prefix="prior"),
                **_flatten_dict(hyperparams, prefix="hp"),
            }
        )

        numeric_metrics: dict[str, float] = {}
        for src in (diagnostics, metrics):
            for k, v in src.items():
                if v is not None and isinstance(v, (int, float)):
                    numeric_metrics[k] = float(v)
        if ensemble_weight is not None:
            numeric_metrics["ensemble_weight"] = float(ensemble_weight)

        if numeric_metrics:
            mlflow.log_metrics(numeric_metrics)

        if artifacts:
            for art in artifacts:
                art_path = Path(art)
                if art_path.exists():
                    mlflow.log_artifact(str(art_path))

        run_id = run.info.run_id

    append_experiment_log(
        {
            "stage": stage,
            "model_name": model_name,
            "version": version,
            "config_tag": config_tag,
            "seed": seed,
            "data_snapshot_hash": data_snapshot_hash,
            "git_commit": commit,
            "rhat_max": diagnostics.get("rhat_max", ""),
            "ess_min": diagnostics.get("ess_min", ""),
            "n_divergences": diagnostics.get("n_divergences", ""),
            "rps": metrics.get("rps", ""),
            "logloss": metrics.get("logloss", ""),
            "brier": metrics.get("brier", ""),
            "ece": metrics.get("ece", ""),
            "coverage": metrics.get("coverage", ""),
            "sharpe": metrics.get("sharpe", ""),
            "status": status,
            "mlflow_run_id": run_id,
            "notes": notes,
        }
    )
    logger.info("Logged MLflow run %s (%s:%s) status=%s", run_id, model_name, version, status)
    return run_id
