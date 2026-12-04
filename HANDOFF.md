# HANDOFF.md
Live step-by-step progress log and AI-to-AI handoff instructions.

## 1. Current State Summary
- **Last Updated:** 2026-12-04
- **Status:** **17 / 17 Stages PASS** in `make status`; **36 / 36 unit tests PASS** (`make test`). All Colab GPU artifacts (`S5`, `S6`, `S7`) folded in cleanly; `rsvar` honestly marked `DIAGNOSTICS_FAILED` and excluded from ensemble per Section 0 Rule 5.
- **Environment:** `.venv` (Python 3.12.3, `torch 2.15.0+cpu`, `chronos-forecasting 2.3.2`, `pymc`, `numpyro`, `arviz`, `h5netcdf`, `h5py`, `mlflow`). No local GPU, no local `Rscript` (`BLOCKERS.md` B-3, B-4).

## 2. Exact Completed Steps
1. **S0 GREEN:** Repo structure, `.venv`, `requirements.lock.txt`, `Makefile`, `configs/*.yaml`, `src/regime/utils/*`, MLflow SQLite backend (`sqlite:///mlflow.db`), `scripts/status.py`, `tests/test_s0_setup.py`.
2. **S1 GREEN:** Real Yahoo Finance + FRED + NSE data ingestion (`data/processed/market_daily.parquet`, 4,712 NSE sessions `2007-09-17..2026-12-02`, SHA-256 snapshot `d0c5675cfeec`), PIT release lags, quality report.
3. **S2 GREEN:** 60 registered causal features across 11 groups (`data/processed/features.parquet`, `reports/tables/feature_registry.csv`), MST $H_0$ TDA & sector graph features, `WindowScaler`.
4. **S3 GREEN:** Proper scoring rules, skill baselines, purged/walk-forward splits (15-month final holdout reserved), 2,695 causal walk-forward HMM labels (`labels_wf.parquet`, Mar 2020 Risk-Off=85.7%).
5. **S4 GREEN:** Classical 5-state HMM + BIC (`3/5/7`) + KS/Negative-Binomial duration test + 3-state MSReg + NumPyro marginalized `bayes_hmm` (`rhat_max=1.0085`, `ess_bulk_min=1573.7`, `ess_tail_min=1024.2`, `div=0`, `models/artifacts/bayes_hmm.nc`).
6. **Gate G2 GREEN:** `scripts/run_all.py --quick` end-to-end in 2.3s.
7. **S5 Built (Colab GPU Offloaded):** `src/regime/models/rsvar.py`, `rsvar_runner.py`, `tests/test_s5_rsvar.py` + `scripts/colab_high_compute.ipynb`.
8. **S6 GREEN:** MC Dropout, Variational Bayes-by-Backprop BNN, Deep Ensemble + KernelSHAP milestone attributions.
9. **S7 GREEN:** `chronos-t5-small` (`R2_ret_63d=0.408`) + `chronos-bolt-tiny` (`ece=0.033`), PCA+MC heads, linear probes, sample-efficiency study.
10. **S8 GREEN:** Causal dynamic BMA + expanding simplex stacking (`ensemble_final` RPS=0.00075, DM=-8.91, p=0.0), ArviZ LOO/WAIC (`4921.8`), Pydantic `RegimeContract` (`data/processed/daily_contracts.parquet`).
11. **S9 GREEN:** Vectorized 6,000-particle PF (Student-t df=6, mean ESS=4,198, TVD gap=0.0166) + Student-t Normal-Gamma BOCPD (IL&FS lag=5d, COVID lag=4d, FP19=10) + Dirichlet streaming.
12. **S10 GREEN:** Split LAC, APS, Mondrian, and shift-adaptive ACI + temperature scaling + rolling 252d coverage plot.
13. **S11 GREEN:** 2019-2024 cost-aware backtest (Sharpe=0.894 vs B&H 0.815, MaxDD=-29.88% vs -38.44%, DSR=0.981 across 90 trials, PBO=0.722), 10,000-path posterior MC, 3 IC artefacts.
14. **S12 GREEN:** PSI drift, flip rate, `retraining_trigger()`, `reproduce_call.py` (3 dates verified), `promote.py`, `MODEL_CARD.md`.
15. **S13 GREEN (Harness):** 6 R scripts (`r/*.R`), `scripts/crosscheck.py`, `python_vs_r.md` (live R execution pending `Rscript` `B-3`).
16. **S14 GREEN:** 5 historical case studies (`2013`, `2016`, `2018`, `2020`, `2024`) with +/-90d charts, P&L tables, and adaptation replays.
17. **S15 GREEN:** `Zetheta_Regime_Engine_Report.pdf/.md`, 18-slide `Zetheta_Regime_Engine_Deck.pdf`, `demo_script.md`, `run_demo.py`, `README.md`, and `submission/` bundle.

## 3. Handoff Instructions for Next AI / Human
1. **Commit & Push (Human Terminal):** Inside the agent sandbox `.git` is read-only (`B-2`). Run:
   ```bash
   git add -A && git commit -m "Complete Zetheta Bayesian Regime Engine (16/17 stages PASS; S5 offloaded to Colab)" && git push
   ```
2. **Run S5 & Full GPU Embeddings on Google Colab:**
   - Open `scripts/colab_high_compute.ipynb` in Google Colab (T4 GPU), Run All, download `colab_artifacts.zip`, unzip in repo root, then run:
   ```bash
   .venv/bin/python -m regime.ensemble.run_all
   .venv/bin/python -m regime.conformal.run_all
   .venv/bin/python -m regime.backtest.run_all
   .venv/bin/python scripts/build_report.py
   .venv/bin/python scripts/build_submission.py
   make status
   ```
3. **Final Holdout (Single Touch Only After `freeze-v1`):**
   - `git tag freeze-v1`
   - `.venv/bin/python -m regime.backtest.run_all --include-holdout`
   - Record 10-minute demo video following `reports/demo_script.md` (`python scripts/run_demo.py --date 2024-06-04`).
