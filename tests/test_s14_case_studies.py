"""Stage S14 acceptance test for case studies."""

from __future__ import annotations

import pandas as pd
import pytest

from regime.utils.config import PROJECT_ROOT


@pytest.mark.acceptance
def test_s14_case_studies_acceptance() -> None:
    cs_md = PROJECT_ROOT / "reports" / "case_studies" / "CASE_STUDIES.md"
    cs_csv = PROJECT_ROOT / "reports" / "tables" / "case_studies_summary.csv"
    assert cs_md.exists(), "Run scripts/run_case_studies.py first"
    assert cs_csv.exists()
    df = pd.read_csv(cs_csv)
    assert len(df) >= 4
    for slug in ["2013_taper_tantrum", "2018_ilfs", "2020_covid", "2024_election"]:
        assert (PROJECT_ROOT / "reports" / "figures" / f"cs_{slug}.png").exists()
