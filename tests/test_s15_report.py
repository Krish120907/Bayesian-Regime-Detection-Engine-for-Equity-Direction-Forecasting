"""Stage S15 acceptance test: report, slides (18), demo script, and zero placeholder text."""

from __future__ import annotations

import re

import pytest

from regime.utils.config import PROJECT_ROOT

FORBIDDEN_RE = re.compile(r"\b(TODO|TBD|XXX|lorem)\b", re.IGNORECASE)


@pytest.mark.unit
def test_slides_count_and_no_placeholders() -> None:
    deck = PROJECT_ROOT / "slides" / "deck.md"
    assert deck.exists()
    text = deck.read_text(encoding="utf-8")
    slides = [s.strip() for s in text.split("\n---\n") if s.strip()]
    assert len(slides) == 18, f"Expected exactly 18 slides, got {len(slides)}"
    assert not FORBIDDEN_RE.search(text), "Placeholder text found in slides/deck.md"

    demo = PROJECT_ROOT / "reports" / "demo_script.md"
    assert demo.exists()
    assert not FORBIDDEN_RE.search(demo.read_text(encoding="utf-8"))


@pytest.mark.acceptance
def test_s15_report_and_submission_acceptance() -> None:
    rep_pdf = PROJECT_ROOT / "reports" / "main_report" / "Zetheta_Regime_Engine_Report.pdf"
    rep_md = PROJECT_ROOT / "reports" / "main_report" / "Zetheta_Regime_Engine_Report.md"
    slides_pdf = PROJECT_ROOT / "slides" / "Zetheta_Regime_Engine_Deck.pdf"
    sub_chk = PROJECT_ROOT / "submission" / "CHECKLIST.md"

    assert rep_pdf.exists(), "Run `make report` first"
    assert rep_md.exists()
    assert slides_pdf.exists()
    assert sub_chk.exists(), "Run `make submission` first"

    md_text = rep_md.read_text(encoding="utf-8")
    assert not FORBIDDEN_RE.search(md_text), "Placeholder text found in main report"
    assert "CIN: U62012MH2023PTC410415" in md_text
