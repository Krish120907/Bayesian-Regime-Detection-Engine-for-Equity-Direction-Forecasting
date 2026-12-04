"""Pydantic RegimeContract output schema and daily JSON/Parquet serializer."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field, field_validator


class HealthFlags(BaseModel):
    bocpd: float = 0.0
    recon_gap: float = 0.0
    psi_max: float = 0.0
    ood: bool = False


class RegimeContract(BaseModel):
    """Daily production output schema for the Indian equity regime engine."""

    date: str
    regime_probs: list[float] = Field(..., min_length=5, max_length=5)
    conformal_set: list[int]
    conformal_lower: list[float] = Field(..., min_length=5, max_length=5)
    conformal_upper: list[float] = Field(..., min_length=5, max_length=5)
    dominant_model: str
    dominant_weight: float = Field(..., ge=0.0, le=1.0)
    epistemic: float = Field(..., ge=0.0)
    aleatoric: float = Field(..., ge=0.0)
    health_flags: HealthFlags
    model_versions: dict[str, str]
    data_snapshot_hash: str
    inference_timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    conviction: float = Field(..., ge=0.0, le=1.0)

    @field_validator("regime_probs")
    @classmethod
    def check_simplex(cls, v: list[float]) -> list[float]:
        s = sum(v)
        if abs(s - 1.0) > 1e-4:
            raise ValueError(f"regime_probs must sum to 1.0, got {s}")
        if any(x < -1e-9 or x > 1.0 + 1e-9 for x in v):
            raise ValueError(f"regime_probs out of [0, 1]: {v}")
        return v


def contracts_to_parquet(contracts: list[RegimeContract], out_path: Path) -> Path:
    """Serialize a list of RegimeContract objects to Parquet."""
    rows: list[dict[str, Any]] = []
    for c in contracts:
        d = c.model_dump()
        for k in range(5):
            d[f"prob_{k}"] = d["regime_probs"][k]
            d[f"lower_{k}"] = d["conformal_lower"][k]
            d[f"upper_{k}"] = d["conformal_upper"][k]
        d["conformal_set"] = json.dumps(d["conformal_set"])
        d["health_flags"] = json.dumps(d["health_flags"])
        d["model_versions"] = json.dumps(d["model_versions"])
        d.pop("regime_probs")
        d.pop("conformal_lower")
        d.pop("conformal_upper")
        rows.append(d)
    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return out_path
