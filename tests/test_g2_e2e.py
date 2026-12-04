"""Gate G2 acceptance test: thin end-to-end pipeline under 15 minutes."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from regime.utils.config import PROJECT_ROOT


@pytest.mark.acceptance
def test_g2_e2e_quick() -> None:
    res = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "run_all.py"), "--quick"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert res.returncode == 0, f"Gate G2 failed:\n{res.stderr}\n{res.stdout}"
    htmls = list((PROJECT_ROOT / "reports" / "validation_pack").glob("ic_artefact_g2_*.html"))
    assert len(htmls) >= 1
    content = htmls[0].read_text(encoding="utf-8")
    assert "CIN: U62012MH2023PTC410415" in content
