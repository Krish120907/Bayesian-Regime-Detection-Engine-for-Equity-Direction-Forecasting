"""Configuration loading and path resolution utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_config(name: str) -> dict[str, Any]:
    """Load a YAML configuration file from ``configs/``.

    Parameters
    ----------
    name : str
        Config filename with or without ``.yaml`` extension (e.g. ``"data"`` or ``"data.yaml"``).

    Returns
    -------
    dict[str, Any]
        Parsed YAML mapping.
    """
    fname = name if name.endswith(".yaml") else f"{name}.yaml"
    path = PROJECT_ROOT / "configs" / fname
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data or {}
