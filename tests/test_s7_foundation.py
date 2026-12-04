"""Stage S7 unit and acceptance tests for causal foundation model embeddings."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from regime.models.foundation import extract_rolling_windows, ffill_stride_embeddings
from regime.utils.config import PROJECT_ROOT


@pytest.mark.unit
def test_embedding_causality_and_alignment() -> None:
    rng = np.random.default_rng(42)
    series = rng.normal(0.0, 0.01, size=400).astype(np.float32)

    idx_full, win_full = extract_rolling_windows(series, window=252, stride=5)
    # Truncate at t=310 (inclusive -> length 311)
    idx_trunc, win_trunc = extract_rolling_windows(series[:311], window=252, stride=5)

    assert len(idx_trunc) > 0
    for pos, i in enumerate(idx_trunc):
        assert i == idx_full[pos]
        np.testing.assert_allclose(win_trunc[pos], win_full[pos], atol=1e-7)

    # Ffill causality check
    fake_embs_full = np.arange(len(idx_full) * 4, dtype=np.float32).reshape(len(idx_full), 4)
    fake_embs_trunc = fake_embs_full[: len(idx_trunc)]
    daily_full = ffill_stride_embeddings(idx_full, fake_embs_full, 400)
    daily_trunc = ffill_stride_embeddings(idx_trunc, fake_embs_trunc, 311)
    np.testing.assert_allclose(daily_full[:311], daily_trunc, equal_nan=True)


@pytest.mark.acceptance
def test_s7_foundation_acceptance() -> None:
    oof_1 = PROJECT_ROOT / "data" / "interim" / "oof_foundation_chronos.parquet"
    oof_2 = PROJECT_ROOT / "data" / "interim" / "oof_foundation_second.parquet"
    man_1 = PROJECT_ROOT / "data" / "interim" / "emb_chronos_small_manifest.json"
    eff_csv = PROJECT_ROOT / "reports" / "tables" / "s7_sample_efficiency.csv"
    probes_csv = PROJECT_ROOT / "reports" / "tables" / "s7_linear_probes.csv"

    assert oof_1.exists(), "Run S7 foundation runner first"
    assert oof_2.exists()
    assert man_1.exists()
    assert eff_csv.exists()
    assert probes_csv.exists()

    man = json.loads(man_1.read_text(encoding="utf-8"))
    emb = np.load(PROJECT_ROOT / "data" / "interim" / "emb_chronos_small.npy")
    assert len(emb) == man["n_rows"]
