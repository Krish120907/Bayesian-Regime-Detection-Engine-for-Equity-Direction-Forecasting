"""Stage S2 unit and acceptance tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from regime.data.pipeline import PROCESSED_MARKET_PATH
from regime.features.build import PROCESSED_FEATURES_PATH, WindowScaler, build_features
from regime.features.registry import REGISTRY
from regime.utils.config import PROJECT_ROOT, load_config


@pytest.mark.unit
def test_feature_registry_complete() -> None:
    build_features  # ensure all modules imported
    specs = REGISTRY.specs
    assert len(specs) >= 35
    for name, spec in specs.items():
        assert spec.name == name
        assert spec.group
        assert spec.economic_rationale
        assert spec.regime_informed
        assert spec.release_lag >= 0
        assert spec.version


@pytest.mark.unit
def test_feature_causality() -> None:
    """Truncating raw data at t must give identical feature values at t."""
    if not PROCESSED_MARKET_PATH.exists():
        pytest.skip("Processed market data not yet built")
    mkt = pd.read_parquet(PROCESSED_MARKET_PATH)
    full_feats = build_features(mkt, save=False)

    rng = np.random.default_rng(42)
    sample_indices = rng.choice(np.arange(350, len(mkt) - 10), size=4, replace=False)
    for t_idx in sample_indices:
        trunc_mkt = mkt.iloc[: t_idx + 1]
        trunc_feats = build_features(trunc_mkt, save=False)
        pd.testing.assert_series_equal(
            full_feats.iloc[t_idx],
            trunc_feats.iloc[t_idx],
            check_names=False,
            rtol=1e-10,
            atol=1e-10,
        )


@pytest.mark.unit
def test_window_scaler_no_leakage() -> None:
    idx = pd.date_range("2020-01-01", periods=100, freq="B")
    df = pd.DataFrame({"a": np.arange(100, dtype=float), "b": np.sin(np.arange(100))}, index=idx)
    scaler = WindowScaler()
    scaler.fit(df.iloc[:50])
    assert scaler.mean_[0] == pytest.approx(24.5)
    tr = scaler.transform(df.iloc[50:])
    assert tr["a"].mean() > 2.0


@pytest.mark.acceptance
def test_s2_features_acceptance() -> None:
    assert PROCESSED_FEATURES_PATH.exists(), "Run `make features` first"
    feats = pd.read_parquet(PROCESSED_FEATURES_PATH)
    cfg = load_config("features")
    warmup = int(cfg.get("warmup_days", 252))
    max_nan = float(cfg.get("max_nan_fraction_post_warmup", 0.02))

    assert feats.shape[1] >= 35, f"Expected >= 35 features, got {feats.shape[1]}"
    post_warmup = feats.iloc[warmup:]
    nan_frac = float(post_warmup.isna().mean().mean())
    assert nan_frac < max_nan, f"Post-warmup NaN fraction {nan_frac:.4f} >= {max_nan}"
    assert (PROJECT_ROOT / "reports" / "tables" / "feature_registry.csv").exists()
