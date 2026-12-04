# Bayesian Regime Detection Engine for Indian Equity Direction Forecasting (Zetheta)

**CIN:** `U62012MH2023PTC410415` | **Confidentiality:** Strictly Private and Confidential

An autonomous, audit-defensible probabilistic regime-detection engine over five ordinal Indian equity market regimes (`0=Risk-Off`, `1=Post-Shock`, `2=Transitional`, `3=Late-Cycle`, `4=Risk-On`), wrapped in shift-adaptive Conformal Prediction (Split, APS, Mondrian, ACI) to drive a cost-aware dynamic equity allocation overlay.

## Architecture Overview

```
Raw Sources (Yahoo Finance, FRED, NSE)
  └─> S1 PIT Data Pipeline (NSE Calendar, Release Lags, Quality Audit, SHA-256 Snapshot)
        └─> S2 60 Causal Features (Returns, Trend, Vol, VIX, Breadth, Macro, Flows, CapSeg, Global, MST TDA, Sector Graph)
              └─> S3 Pre-Registered Evaluation & Walk-Forward Filtered HMM Labels
                    ├─> S4 Classical 5-State HMM + Duration Test + MSReg + Marginalized Bayesian HMM (NumPyro)
                    ├─> S5 Bayesian RS-VAR(1) with LKJ Covariance & Regime-Conditional IRFs
                    ├─> S6 Bayesian Deep Learning (MC Dropout, Variational BNN, Deep Ensemble + SHAP)
                    └─> S7 Foundation Models (Chronos-T5-Small + Chronos-Bolt-Tiny + Sample Efficiency)
                          └─> S8 Causal BMA / Expanding Simplex Stacking + Pydantic RegimeContract
                                ├─> S9 Two-Speed Online Inference (6k Particle Filter + Student-t BOCPD)
                                ├─> S10 Conformal Prediction (Split, APS, Mondrian, ACI) -> Conviction
                                └─> S11-S15 Backtest (DSR/PBO), Posterior MC, IC Artefacts, Case Studies, Report
```

## Quickstart

```bash
# 1. Setup virtual environment
make setup

# 2. Check all stage acceptance gates
make status

# 3. Run fast unit test suite (< 1 min)
make test

# 4. Run one-command live call demo
python scripts/run_demo.py --date 2024-06-04

# 5. Build final report, 18-slide deck, and submission/ bundle
make report submission
```

## High-Compute GPU Execution (Google Colab)
For full GPU-accelerated `K=5, D=6` Bayesian RS-VAR(1) and stride-1 `chronos-t5-base` embeddings, open [`scripts/colab_high_compute.ipynb`](scripts/colab_high_compute.ipynb) in Google Colab (T4/L4/A100), run all cells, and unzip `colab_artifacts.zip` into the repo root.

## Reproducibility & Governance
- Deterministic seeds (`src/regime/utils/seeds.py`), pinned `requirements.lock.txt`, and SHA-256 dataset snapshots (`data/snapshots/latest.json`).
- Every model run is logged to MLflow (`sqlite:///mlflow.db`), `reports/tables/experiment_log.csv`, and immutable JSON records under `registry/<model>/<version>.json`.
- Reproduce any historical call deterministically: `python scripts/reproduce_call.py --date YYYY-MM-DD`.
- See `PROGRESS.md`, `DECISIONS.md`, `BLOCKERS.md`, and `HANDOFF.md` for full audit lineage.
