"""Assemble the final Zetheta submission/ directory (`make submission`)."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

from regime.utils.config import PROJECT_ROOT
from regime.utils.logging import get_logger

logger = get_logger(__name__)


def build_submission() -> Path:
    sub_dir = PROJECT_ROOT / "submission"
    if sub_dir.exists():
        shutil.rmtree(sub_dir)
    sub_dir.mkdir(parents=True, exist_ok=True)

    # 1. Main report (PDF + editable MD)
    rep_dir = sub_dir / "main_report"
    rep_dir.mkdir()
    for fname in ["Zetheta_Regime_Engine_Report.pdf", "Zetheta_Regime_Engine_Report.md"]:
        src = PROJECT_ROOT / "reports" / "main_report" / fname
        if src.exists():
            shutil.copy2(src, rep_dir / fname)

    # 2. Slides (PDF + editable MD)
    sl_dir = sub_dir / "slides"
    sl_dir.mkdir()
    for fname in ["Zetheta_Regime_Engine_Deck.pdf", "deck.md"]:
        src = PROJECT_ROOT / "slides" / fname
        if src.exists():
            shutil.copy2(src, sl_dir / fname)

    # 3. Model Card, Validation Pack, Case Studies, Backtest Tables, Demo Script
    for src, dst_sub in [
        (PROJECT_ROOT / "reports" / "model_card" / "MODEL_CARD.md", "model_card/MODEL_CARD.md"),
        (PROJECT_ROOT / "reports" / "demo_script.md", "demo_script.md"),
        (PROJECT_ROOT / "reports" / "case_studies" / "CASE_STUDIES.md", "case_studies/CASE_STUDIES.md"),
    ]:
        if src.exists():
            dst = sub_dir / dst_sub
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    shutil.copytree(PROJECT_ROOT / "reports" / "validation_pack", sub_dir / "validation_pack", dirs_exist_ok=True)
    shutil.copytree(PROJECT_ROOT / "reports" / "tables", sub_dir / "tables", dirs_exist_ok=True)

    # 4. R codebase zip
    r_zip = sub_dir / "r_codebase.zip"
    with zipfile.ZipFile(r_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for rf in sorted((PROJECT_ROOT / "r").glob("*")):
            if rf.is_file():
                zf.write(rf, arcname=f"r/{rf.name}")

    # 5. Checklist
    items = [
        ("Main Report (PDF + MD)", (rep_dir / "Zetheta_Regime_Engine_Report.pdf").exists()),
        ("18-Slide Deck (PDF + MD)", (sl_dir / "Zetheta_Regime_Engine_Deck.pdf").exists()),
        ("Model Card", (sub_dir / "model_card" / "MODEL_CARD.md").exists()),
        ("Validation Pack", (sub_dir / "validation_pack").exists()),
        ("R Codebase Zip", r_zip.exists()),
        ("Backtest Outputs", (sub_dir / "tables" / "backtest_metrics.csv").exists()),
        ("Demo Script", (sub_dir / "demo_script.md").exists()),
    ]
    chk_lines = ["# Zetheta Submission Checklist", "", "CIN: U62012MH2023PTC410415", ""]
    for label, ok in items:
        mark = "x" if ok else " "
        chk_lines.append(f"- [{mark}] {label}")
    (sub_dir / "CHECKLIST.md").write_text("\n".join(chk_lines), encoding="utf-8")
    logger.info("Assembled submission/ folder (%d checklist items)", len(items))
    return sub_dir


if __name__ == "__main__":
    build_submission()
