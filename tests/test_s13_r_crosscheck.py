"""Stage S13 unit and acceptance tests for R codebase and Python-vs-R harness."""

from __future__ import annotations

import pytest

from regime.utils.config import PROJECT_ROOT


@pytest.mark.unit
def test_r_scripts_exist() -> None:
    for rel in ["r/hmm.R", "r/msw.R", "r/bayes.R", "r/changepoint.R", "r/conformal.R", "r/crosscheck.R"]:
        assert (PROJECT_ROOT / rel).exists(), f"Missing R script: {rel}"


@pytest.mark.acceptance
def test_s13_r_crosscheck_acceptance() -> None:
    md_path = PROJECT_ROOT / "reports" / "validation_pack" / "python_vs_r.md"
    assert md_path.exists(), "Run scripts/crosscheck.py first"
    txt = md_path.read_text(encoding="utf-8")
    assert "Python vs R Cross-Validation Pack" in txt
