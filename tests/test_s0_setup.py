"""Stage S0 acceptance and unit tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from regime.utils import (
    PROJECT_ROOT,
    load_config,
    load_model_record,
    log_model_run,
    register_model_version,
    set_all_seeds,
)


@pytest.mark.unit
def test_set_all_seeds_reproducible() -> None:
    set_all_seeds(42)
    a = np.random.rand(5)
    set_all_seeds(42)
    b = np.random.rand(5)
    np.testing.assert_allclose(a, b)


@pytest.mark.unit
def test_configs_loadable() -> None:
    for name in ["data", "release_lags", "features", "eval", "models", "overlay", "events"]:
        cfg = load_config(name)
        assert isinstance(cfg, dict) and len(cfg) > 0


@pytest.mark.unit
def test_registry_immutable(tmp_path: Path) -> None:
    path = register_model_version(
        model_name="dummy_test",
        version="v0.0.1",
        data_snapshot_hash="abc123",
        metrics={"rps": 0.25},
        registry_root=tmp_path,
    )
    assert path.exists()
    rec = load_model_record("dummy_test", "v0.0.1", registry_root=tmp_path)
    assert rec["data_snapshot_hash"] == "abc123"
    with pytest.raises(FileExistsError):
        register_model_version(
            model_name="dummy_test",
            version="v0.0.1",
            data_snapshot_hash="abc123",
            registry_root=tmp_path,
        )


@pytest.mark.acceptance
def test_s0_scaffolding_and_dummy_mlflow(tmp_path: Path) -> None:
    """Verify repo structure, configs, MLflow logging, and experiment_log.csv."""
    for rel in [
        "configs/eval.yaml",
        "Makefile",
        "PROGRESS.md",
        "DECISIONS.md",
        "BLOCKERS.md",
        "HANDOFF.md",
        "src/regime/utils/seeds.py",
        "src/regime/utils/mlflow_utils.py",
        "src/regime/utils/registry.py",
    ]:
        assert (PROJECT_ROOT / rel).exists(), f"Missing required S0 file: {rel}"

    mlruns_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    run_id = log_model_run(
        model_name="s0_smoke_dummy",
        version="v0",
        data_snapshot_hash="s0_smoke_hash",
        priors={"dummy_prior": 1.0},
        hyperparams={"dummy_hp": 2},
        diagnostics={"rhat_max": 1.0, "ess_min": 500, "n_divergences": 0},
        metrics={"rps": 0.2, "logloss": 1.6, "brier": 0.8, "ece": 0.05, "coverage": 0.9},
        ensemble_weight=0.0,
        seed=42,
        stage="S0",
        config_tag="smoke",
        status="SMOKE_OK",
        tracking_uri=mlruns_uri,
    )
    assert isinstance(run_id, str) and len(run_id) > 0

    exp_log = PROJECT_ROOT / "reports" / "tables" / "experiment_log.csv"
    assert exp_log.exists()
    with exp_log.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert any(r["mlflow_run_id"] == run_id for r in rows)
