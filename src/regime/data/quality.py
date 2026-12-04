"""Data quality audit: missingness, gaps, outliers, stale runs, and duplicate dates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from regime.utils.config import PROJECT_ROOT, load_config
from regime.utils.logging import get_logger

logger = get_logger(__name__)


def _max_stale_run(series: pd.Series) -> int:
    """Return longest run of consecutive identical non-null values."""
    s = series.dropna()
    if s.empty:
        return 0
    diff = s.ne(s.shift()).cumsum()
    return int(s.groupby(diff).size().max())


def run_quality_audit(
    df: pd.DataFrame,
    coverage_start: str | None = None,
    out_csv: Path | None = None,
    out_md: Path | None = None,
) -> pd.DataFrame:
    """Compute column-level quality diagnostics and save CSV + Markdown summary."""
    cfg = load_config("data")
    cov_start = pd.Timestamp(coverage_start or cfg.get("coverage_check_start", "2008-01-01"))
    outlier_thresh = float(cfg.get("quality", {}).get("outlier_abs_return_threshold", 0.15))

    sub = df.loc[df.index >= cov_start]
    dup_dates = int(df.index.duplicated().sum())
    max_calendar_gap_days = int(df.index.to_series().diff().dt.days.max() or 0)

    rows: list[dict[str, Any]] = []
    for col in df.columns:
        s_all = df[col]
        s_cov = sub[col]
        missing_pct_all = float(s_all.isna().mean() * 100.0)
        coverage_2008_pct = float(s_cov.notna().mean() * 100.0)

        outliers = 0
        if col.endswith("_close") or col.endswith("_open") or col.endswith("_high") or col.endswith("_low"):
            ret = s_all.pct_change(fill_method=None)
            outliers = int((ret.abs() > outlier_thresh).sum())

        stale_run = _max_stale_run(s_all) if "_is_" not in col and not col.endswith("_proxy") else 0
        first_valid = s_all.first_valid_index()
        last_valid = s_all.last_valid_index()
        rows.append(
            {
                "column": col,
                "n_rows": int(len(df)),
                "missing_pct_all": round(missing_pct_all, 3),
                "coverage_2008_pct": round(coverage_2008_pct, 3),
                "outlier_count_15pct": outliers,
                "max_stale_run": stale_run,
                "first_valid": str(first_valid.date()) if first_valid is not None else "",
                "last_valid": str(last_valid.date()) if last_valid is not None else "",
            }
        )

    report_df = pd.DataFrame(rows)
    csv_path = out_csv or (PROJECT_ROOT / "reports" / "tables" / "data_quality.csv")
    md_path = out_md or (PROJECT_ROOT / "reports" / "tables" / "data_quality.md")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(csv_path, index=False)

    req_cols = cfg.get("required_columns", [])
    req_sub = report_df[report_df["column"].isin(req_cols)]
    cols_to_show = ["column", "coverage_2008_pct", "missing_pct_all", "outlier_count_15pct", "first_valid"]
    header_line = "| " + " | ".join(cols_to_show) + " |"
    sep_line = "| " + " | ".join(["---"] * len(cols_to_show)) + " |"
    body_lines = [
        "| " + " | ".join(str(row[c]) for c in cols_to_show) + " |"
        for _, row in req_sub[cols_to_show].iterrows()
    ]
    md_table = "\n".join([header_line, sep_line, *body_lines])

    lines = [
        "# Data Quality Summary",
        "",
        f"- Total NSE sessions: **{len(df)}** ({df.index.min().date()} to {df.index.max().date()})",
        f"- Duplicate index dates: **{dup_dates}**",
        f"- Max calendar gap between NSE sessions: **{max_calendar_gap_days} days**",
        f"- Coverage check window: **{cov_start.date()} onward**",
        "",
        "## Required Columns Coverage (Target >= 95%)",
        "",
        md_table,
        "",
        "## Proxy & Splicing Notes",
        "- `gilt10y_yield`: uses OECD `INDIRLTLT01STM` (2011-12+) and causal `IRSTCI01INM156N + 0.85%` splice for 2008-2011 (`gilt10y_is_spliced=1.0`). Raw un-spliced column preserved as `gilt10y_yield_raw`.",
        "- `fii_flow_proxy` / `dii_flow_proxy`: causal market-observable proxies (`flow_proxy=1.0`) when full daily FII/DII history CSV is absent.",
        "- Breadth & smallcap proxies: documented surrogates from 8 NSE sector indices + Midcap 50 / Next 50 (`breadth_proxy=1.0`, `smallcap_proxy=1.0`).",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved data quality report to %s and %s", csv_path, md_path)
    return report_df
