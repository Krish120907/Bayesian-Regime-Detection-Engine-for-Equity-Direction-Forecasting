"""Run acceptance tests per stage and print PASS/FAIL summary table (`make status`)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

STAGES = [
    ("S0", "Setup & Scaffolding", "tests/test_s0_setup.py"),
    ("S1", "Data Engineering", "tests/test_s1_data.py"),
    ("S2", "Feature Engineering", "tests/test_s2_features.py"),
    ("S3", "Evaluation & Labels", "tests/test_s3_eval_labels.py"),
    ("S4", "Classical & Bayesian HMM", "tests/test_s4_models.py"),
    ("G2", "Thin E2E Gate", "tests/test_g2_e2e.py"),
    ("S5", "Bayesian RS-VAR", "tests/test_s5_rsvar.py"),
    ("S6", "Bayesian Deep Learning", "tests/test_s6_bdl.py"),
    ("S7", "Foundation Models", "tests/test_s7_foundation.py"),
    ("S8", "Ensembling & Contract", "tests/test_s8_ensemble.py"),
    ("S9", "Online Inference", "tests/test_s9_online.py"),
    ("S10", "Conformal Prediction", "tests/test_s10_conformal.py"),
    ("S11", "Backtest & MC", "tests/test_s11_backtest.py"),
    ("S12", "Governance & Reproduce", "tests/test_s12_governance.py"),
    ("S13", "R Cross-Check", "tests/test_s13_r_crosscheck.py"),
    ("S14", "Case Studies", "tests/test_s14_case_studies.py"),
    ("S15", "Report & Packaging", "tests/test_s15_report.py"),
]


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    pytest_bin = root / ".venv" / "bin" / "pytest"
    cmd_base = [str(pytest_bin) if pytest_bin.exists() else sys.executable, "-m", "pytest"]
    if pytest_bin.exists():
        cmd_base = [str(pytest_bin)]

    print(f"{'Stage':<6} | {'Name':<26} | {'Status':<10}")
    print("-" * 48)
    any_fail = False
    for code, name, test_file in STAGES:
        path = root / test_file
        if not path.exists():
            status = "NOT_BUILT"
            any_fail = True
        else:
            res = subprocess.run(
                [*cmd_base, str(path), "-m", "acceptance", "-q"],
                cwd=root,
                capture_output=True,
                text=True,
            )
            if res.returncode == 0:
                status = "PASS"
            else:
                status = "FAIL"
                any_fail = True
        print(f"{code:<6} | {name:<26} | {status:<10}")
    return 0 if not any_fail else 1


if __name__ == "__main__":
    raise SystemExit(main())
