# 10-Minute Live Demo Script — Zetheta Indian Equity Regime Engine

**CIN:** `U62012MH2023PTC410415` | **Confidentiality:** Strictly Private and Confidential

## One-Command Live Run
```bash
python scripts/run_demo.py --date 2024-06-04
```

## Minute-by-Minute Narration Guide
- **0:00 – 1:30 | Thesis & Architecture:** Introduce the "Direction Over Price" thesis: calibrated probability distributions over 5 ordinal regimes (`Risk-Off` to `Risk-On`) rather than fragile point price forecasts.
- **1:30 – 3:00 | Point-in-Time Data & 60 Causal Features:** Show `data/snapshots/latest.json` (SHA-256 lineage), `configs/release_lags.yaml`, and `reports/tables/feature_registry.csv` (including MST $H_0$ TDA and sector correlation graph features).
- **3:00 – 5:00 | Heterogeneous Bayesian & Foundation Models:** Walk through `reports/validation_pack/bayes_hmm_diagnostics.md` (marginalized forward algorithm), `s5_rsvar_irf.png` (FII outflow IRF), `bdl_oof_comparison.csv` (epistemic/aleatoric MI), and `s7_sample_efficiency.png` (Chronos-T5-Small & Chronos-Bolt-Tiny).
- **5:00 – 6:30 | Ensembling & Conformal Prediction:** Show `ensemble_vs_members.csv` (causal BMA / stacking + Diebold-Mariano test) and `s10_rolling_coverage.png` (Split, Mondrian, and shift-robust ACI maintaining ~90% coverage).
- **6:30 – 8:00 | Two-Speed Online Inference & Backtest:** Highlight `s9_bocpd_timeline.png` (2018 IL&FS lag=5d, 2020 COVID lag=4d), `s11_backtest_equity.png`, DSR/PBO overfitting checks, and `s11_mc_fan.png`.
- **8:00 – 10:00 | Live Call Walkthrough:** Run `python scripts/run_demo.py --date 2024-06-04` live, inspect the generated `RegimeContract` JSON, conformal set, conviction score, overlay weight, and open the rendered IC HTML memorandum.
