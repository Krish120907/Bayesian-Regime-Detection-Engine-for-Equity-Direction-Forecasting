"""Feature metadata registry enforcing economic rationale, release lag, and versioning."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from regime.utils.config import PROJECT_ROOT


@dataclass(frozen=True)
class FeatureSpec:
    """Metadata specification for a registered causal feature."""

    name: str
    group: str
    description: str
    economic_rationale: str
    regime_informed: str
    release_lag: int
    version: str
    fn: Callable[[pd.DataFrame], pd.Series]

    def to_metadata_dict(self) -> dict[str, str | int]:
        d = asdict(self)
        d.pop("fn", None)
        return d


class FeatureRegistry:
    """Central registry of pure causal feature functions."""

    def __init__(self) -> None:
        self._specs: dict[str, FeatureSpec] = {}

    def register(
        self,
        name: str,
        group: str,
        description: str,
        economic_rationale: str,
        regime_informed: str,
        release_lag: int = 0,
        version: str = "1.0.0",
    ) -> Callable[[Callable[[pd.DataFrame], pd.Series]], Callable[[pd.DataFrame], pd.Series]]:
        """Decorator registering a pure feature computation function."""

        def decorator(fn: Callable[[pd.DataFrame], pd.Series]) -> Callable[[pd.DataFrame], pd.Series]:
            if name in self._specs:
                raise ValueError(f"Duplicate feature registration: {name}")
            self._specs[name] = FeatureSpec(
                name=name,
                group=group,
                description=description,
                economic_rationale=economic_rationale,
                regime_informed=regime_informed,
                release_lag=release_lag,
                version=version,
                fn=fn,
            )
            return fn

        return decorator

    @property
    def specs(self) -> dict[str, FeatureSpec]:
        return dict(self._specs)

    def to_dataframe(self) -> pd.DataFrame:
        rows = [spec.to_metadata_dict() for spec in self._specs.values()]
        return pd.DataFrame(rows)

    def save_table(self, path: Path | None = None) -> Path:
        out = path or (PROJECT_ROOT / "reports" / "tables" / "feature_registry.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        self.to_dataframe().to_csv(out, index=False)
        return out


REGISTRY = FeatureRegistry()
