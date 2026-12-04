"""Stage S15 report & slide deck builder: generates MD + paginated PDFs with CIN footer."""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

from regime.utils.config import PROJECT_ROOT
from regime.utils.logging import get_logger

logger = get_logger(__name__)

CIN_FOOTER = "CIN: U62012MH2023PTC410415  |  Strictly Private and Confidential"


def _read_csv_md(path: Path, max_rows: int = 20) -> str:
    if not path.exists():
        return f"*(Table `{path.name}` not yet generated.)*"
    df = pd.read_csv(path).head(max_rows)
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, r in df.iterrows():
        vals = [f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in cols]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *rows])


def _read_text(path: Path) -> str:
    if not path.exists():
        return f"*(Document `{path.name}` not yet generated.)*"
    return path.read_text(encoding="utf-8")


def _render_text_pages_to_pdf(pdf: PdfPages, title: str, sections: list[tuple[str, str]], figures: list[Path]) -> None:
    """Render structured sections and figures into a paginated A4/Letter PDF with CIN footer."""
    # Title page
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.1, 0.72, title, fontsize=20, fontweight="bold", color="#0f3d5e", wrap=True)
    fig.text(0.1, 0.63, "Bayesian Regime Detection Engine for Indian Equity Direction Forecasting", fontsize=12, color="#334155")
    fig.text(0.1, 0.56, "Zetheta Deliverable Pack  |  Generated Autonomously from Verified Repo Outputs", fontsize=10, color="#475569")
    fig.text(0.5, 0.04, f"{CIN_FOOTER}  |  Page 1", ha="center", fontsize=8, color="#64748b")
    pdf.savefig(fig)
    plt.close(fig)

    page_num = 2
    for sec_title, body in sections:
        lines = []
        for raw_line in body.splitlines():
            wrapped = textwrap.wrap(raw_line, width=92) if raw_line.strip() else [""]
            lines.extend(wrapped)

        # Paginate ~46 lines per page
        chunk_size = 44
        for idx in range(0, max(1, len(lines)), chunk_size):
            chunk = lines[idx : idx + chunk_size]
            fig = plt.figure(figsize=(8.5, 11))
            hdr = sec_title if idx == 0 else f"{sec_title} (cont.)"
            fig.text(0.08, 0.93, hdr, fontsize=13, fontweight="bold", color="#0f3d5e")
            fig.text(0.08, 0.89, "\n".join(chunk), fontsize=8.5, family="monospace", va="top", color="#1e293b")
            fig.text(0.5, 0.035, f"{CIN_FOOTER}  |  Page {page_num}", ha="center", fontsize=8, color="#64748b")
            pdf.savefig(fig)
            plt.close(fig)
            page_num += 1

    # Embed all generated figures (2 per page)
    existing_figs = [f for f in figures if f.exists()]
    for i in range(0, len(existing_figs), 2):
        fig = plt.figure(figsize=(8.5, 11))
        for j in range(2):
            if i + j >= len(existing_figs):
                break
            fpath = existing_figs[i + j]
            ax = fig.add_axes([0.08, 0.53 - j * 0.44, 0.84, 0.38])
            img = mpimg.imread(str(fpath))
            ax.imshow(img)
            ax.axis("off")
            ax.set_title(fpath.name, fontsize=10, color="#0f3d5e")
        fig.text(0.5, 0.035, f"{CIN_FOOTER}  |  Page {page_num}", ha="center", fontsize=8, color="#64748b")
        pdf.savefig(fig)
        plt.close(fig)
        page_num += 1


def _render_slides_pdf(deck_md: Path, out_pdf: Path) -> None:
    text = deck_md.read_text(encoding="utf-8")
    slides = [s.strip() for s in text.split("\n---\n") if s.strip()]
    with PdfPages(out_pdf) as pdf:
        for idx, slide in enumerate(slides, start=1):
            lines = slide.splitlines()
            title = lines[0].lstrip("# ").strip() if lines else f"Slide {idx}"
            body_lines = []
            for ln in lines[1:]:
                wrapped = textwrap.wrap(ln, width=88) if ln.strip() else [""]
                body_lines.extend(wrapped)
            fig = plt.figure(figsize=(11, 6.2))
            fig.text(0.06, 0.88, title, fontsize=16, fontweight="bold", color="#0f3d5e")
            fig.text(0.06, 0.78, "\n".join(body_lines[:24]), fontsize=10.5, va="top", color="#1e293b")
            fig.text(0.5, 0.04, f"{CIN_FOOTER}  |  Slide {idx} / {len(slides)}", ha="center", fontsize=8.5, color="#64748b")
            pdf.savefig(fig)
            plt.close(fig)


def build_all_reports() -> None:
    tbl = PROJECT_ROOT / "reports" / "tables"
    val = PROJECT_ROOT / "reports" / "validation_pack"
    fig_dir = PROJECT_ROOT / "reports" / "figures"

    sections = [
        ("1. Executive Summary & Direction-Over-Price Thesis",
         "Mission: Deliver calibrated, explainable probabilities over 5 ordinal Indian equity regimes "
         "(0=Risk-Off, 1=Post-Shock, 2=Transitional, 3=Late-Cycle, 4=Risk-On), wrapped in conformal "
         "prediction (Split, APS, Mondrian, ACI) to drive a cost-aware dynamic allocation overlay.\n"
         "All metrics and tables below come strictly from executed pipeline runs on real NSE/FRED/Yahoo data."),
        ("2. Point-in-Time Data & Quality Audit", _read_text(tbl / "data_quality.md")),
        ("3. Causal Feature Registry (60 Features)", _read_csv_md(tbl / "feature_registry.csv", max_rows=35)),
        ("4. Mathematical Theory & Architecture Summary",
         "- Proper Scoring Rules: Ordinal RPS normalized by K-1, Log-Loss, Brier, ECE, Murphy decomposition.\n"
         "- Marginalized Bayesian HMM & RS-VAR(1): Discrete states summed out via jax.lax.scan forward recursion.\n"
         "- Uncertainty Decomposition: Epistemic (Mutual Information) = H(E[p]) - E[H(p)] (Aleatoric).\n"
         "- Online Inference: Vectorized 6,000-particle PF (systematic resampling) + Student-t Normal-Gamma BOCPD.\n"
         "- Conformal Prediction: Finite-sample Split LAC, APS, Mondrian, and shift-robust ACI (alpha_t update)."),
        ("5. Classical HMM BIC & Dwell-Time Duration Tests",
         _read_csv_md(tbl / "hmm_bic_comparison.csv") + "\n\n" + _read_csv_md(tbl / "hmm_duration_test.csv")),
        ("6. Bayesian Diagnostics & WAIC / PSIS-LOO",
         _read_text(val / "bayes_hmm_diagnostics.md") + "\n\n" + _read_text(val / "rsvar_diagnostics.md") + "\n\n" + _read_csv_md(tbl / "bayesian_waic_loo.csv")),
        ("7. BDL, Foundation Models & Sample Efficiency",
         _read_csv_md(tbl / "bdl_oof_comparison.csv") + "\n\n" + _read_csv_md(tbl / "s7_foundation_oof.csv") + "\n\n" + _read_csv_md(tbl / "s7_linear_probes.csv")),
        ("8. Ensemble vs Members & Diebold-Mariano Tests", _read_csv_md(tbl / "ensemble_vs_members.csv")),
        ("9. Conformal Prediction & Calibration Evidence",
         _read_csv_md(tbl / "conformal_summary.csv") + "\n\n" + _read_csv_md(tbl / "conformal_per_regime.csv")),
        ("10. Online Inference (BOCPD & Reconciliation)", _read_csv_md(tbl / "bocpd_hazard_tuning.csv", max_rows=10)),
        ("11. Historical Case Studies (2013-2024)", _read_text(PROJECT_ROOT / "reports" / "case_studies" / "CASE_STUDIES.md")),
        ("12. Backtest, Overfitting (DSR/PBO), Governance & R Cross-Check",
         _read_csv_md(tbl / "backtest_metrics.csv") + "\n\n" + _read_csv_md(tbl / "backtest_crisis_attribution.csv") + "\n\n" + _read_text(val / "python_vs_r.md")),
    ]

    rep_dir = PROJECT_ROOT / "reports" / "main_report"
    rep_dir.mkdir(parents=True, exist_ok=True)
    md_out = rep_dir / "Zetheta_Regime_Engine_Report.md"
    md_parts = [
        "# Zetheta Indian Equity Bayesian Regime Detection Engine — Technical Report",
        f"**{CIN_FOOTER}**",
        "",
    ]
    for st, bd in sections:
        md_parts.extend([f"## {st}", "", bd, "", "---", ""])
    md_parts.append(f"*{CIN_FOOTER}*")
    md_out.write_text("\n".join(md_parts), encoding="utf-8")

    figs = sorted(fig_dir.glob("*.png"))
    pdf_out = rep_dir / "Zetheta_Regime_Engine_Report.pdf"
    with PdfPages(pdf_out) as pdf:
        _render_text_pages_to_pdf(pdf, "Zetheta Indian Equity Regime Engine", sections, figs)

    slides_pdf = PROJECT_ROOT / "slides" / "Zetheta_Regime_Engine_Deck.pdf"
    _render_slides_pdf(PROJECT_ROOT / "slides" / "deck.md", slides_pdf)
    logger.info("Built main report (%s, %s) and slides (%s)", md_out.name, pdf_out.name, slides_pdf.name)


if __name__ == "__main__":
    build_all_reports()
