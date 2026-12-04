# Model Card — Zetheta Indian Equity Bayesian Regime Detection Engine

**Version:** `v1.0.0` | **CIN:** `U62012MH2023PTC410415` | **Confidentiality:** Strictly Private and Confidential

---

## 1. Intended Use & Scope
- **Purpose:** Probabilistic nowcasting and 21-day-ahead forecasting over five ordinal Indian equity market regimes (`0=Risk-Off, 1=Post-Shock, 2=Transitional, 3=Late-Cycle, 4=Risk-On`) wrapped in finite-sample / shift-adaptive conformal prediction to drive a risk-managed equity allocation overlay.
- **Out-of-Scope:** Point price forecasting, intraday high-frequency trading, or unhedged leverage.
- **Risk Tier:** Tier-2 Institutional Research & Investment Committee Decision-Support Overlay.

## 2. Label Policy & Evaluation Protocol
- **Pre-registered Protocol:** Frozen in `configs/eval.yaml` prior to OOF inspection.
- **Primary Metric:** Ordinal Ranked Probability Score (RPS, normalized by $K-1$). Tie-break: Multi-class Log-Loss.
- **Walk-Forward Labels:** Expanding-window 5-state Gaussian HMM fit on standardized `[ret_21d, rvol_21d, vix_level, drawdown_252d, breadth_pct_above_50dma]` with **strictly forward-only** filtering (`P(s_t | x_{1:t})`) and multi-feature Risk-On composite ordering. Final 15 months (`2025-09-02` onward) reserved as single-touch holdout.

## 3. Model Family Specifications

| Model | Inputs & Priors | Training Window & Inference | Known Limitations |
|---|---|---|---|
| **Classical 5-State HMM** (`classical_hmm_5state`) | 5 standardized macro/market features; 20 EM restarts | Expanding walk-forward (`min_train=1512d`, step `63d`) | Geometric dwell-time assumption tested via KS (`hmm_duration_test.csv`) |
| **Markov-Switching Regression** (`msreg_3state`) | Daily Nifty 50 log returns; 3 regimes, switching variance | Expanding dev window (`statsmodels.MarkovRegression`) | Mapped from 3 states to 5 ordinal regimes |
| **Bayesian HMM** (`bayes_hmm`) | Daily Nifty 50 log returns; sticky Dirichlet (`diag=10, off=1`), ordered volatility/mean priors, `sigma ~ HalfNormal` | NumPyro NUTS with marginalized `jax.lax.scan` forward likelihood | Univariate emission; K<5 fallback if K=5 fails R-hat<1.01 |
| **Bayesian RS-VAR(1)** (`bayes_rsvar`) | Multivariate vector `[ret_1d, rvol_21d, breadth, fii_5d_sum, ...]`; `A_k ~ Normal(0, 0.2)`, `L_k ~ LKJ(2)` | NumPyro NUTS marginalized forward likelihood + Cholesky IRFs | High parameter count; staged K=3/4 fallback per Section 3.5 |
| **Bayesian Deep Learning** (`bdl_mc_dropout`, `bdl_variational_bnn`, `bdl_deep_ensemble`) | 60 causal PIT features (`WindowScaler`); class-weighted CE; dropout=0.25 / Bayes-by-Backprop KL=1/N / M=10 ensemble | Purged expanding walk-forward (`step=126d`, 15% chronological val tail) | Static cross-sectional window; evaluated honestly vs 1-day persistence |
| **Foundation Hybrids** (`foundation_chronos`, `foundation_second`) | Rolling 252d return windows (stride 5) -> `chronos-t5-small` encoder & `chronos-bolt-tiny` quantile stats -> PCA(32) + MC Dropout | Purged expanding walk-forward; PCA fit in-window only | Stride-5 ffill on CPU; Colab GPU option documented in `BLOCKERS.md` |
| **Online PF & BOCPD** (`particle_filter`, `bocpd_student_t`) | 6,000-particle vectorized PF (Student-t df=6) + Adams-MacKay Normal-Gamma Student-t BOCPD (`hazard=1/200`) | Sequential daily updates + Dirichlet streaming transitions | Tuned on 2018 IL&FS & 2020 COVID breaks; 2019 FP rate reported |
| **Ensemble & Conformal** (`ensemble_final`, `aci`) | Causal BMA (halflife=126d) / expanding simplex stacking + ACI (`gamma=0.01`, `alpha=0.10`) | OOF-aligned strictly causal combination | Assumes member diversity; monitored via PSI, BOCPD, and TVD gap |

## 4. Data Proxies & Governance
- **Proxies:** Pre-2012 India 10Y Gilt spliced causally from FRED `IRSTCI01INM156N + 0.85%` (`gilt10y_is_spliced=1`); market-observable FII/DII flow and sector-index breadth proxies (`flow_proxy=1`, `breadth_proxy=1`).
- **Lineage:** Every daily `RegimeContract` records `data_snapshot_hash`, `model_versions`, `git_commit`, and `health_flags`, and is deterministically reproducible via `scripts/reproduce_call.py --date YYYY-MM-DD`.
