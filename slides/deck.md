# Zetheta Indian Equity Bayesian Regime Engine
### Calibrated Direction-Over-Price Forecasting & Conformal Allocation Overlay
CIN: U62012MH2023PTC410415 | Strictly Private and Confidential

---

## Slide 2: Executive Thesis — Direction Over Price
- Point price forecasts fail under non-stationary regime shifts and heavy-tailed macro shocks.
- Our engine outputs **calibrated probability distributions** over 5 ordinal regimes:
  `0: Risk-Off` -> `1: Post-Shock` -> `2: Transitional` -> `3: Late-Cycle` -> `4: Risk-On`
- Wrapped in **Conformal Prediction (ACI & Mondrian)** to convert uncertainty into an actionable **Conviction Score** and risk-managed **Allocation Overlay**.

---

## Slide 3: Point-in-Time Data Architecture
- **19+ Years of NSE Data:** 4,712 sessions (`2007-09-17` to `2026-12-02`) aligned to the exact Nifty 50 trading calendar.
- **Multi-Source Ingestion:** Yahoo Finance (Nifty 50, Midcap 50, Next 50, India VIX, USD/INR, Brent, DXY, US10Y, Gold, 8 NSE sectors) + FRED (Gilt 10Y, T-Bill 3M, Interbank/Policy Rate, CPI, IIP) + NSE FII/DII.
- **Strict PIT Discipline:** Every series lagged per `configs/release_lags.yaml`; deterministic SHA-256 dataset snapshots (`d0c5675cfeec`); zero return/flow forward-filling; explicit proxy flags.

---

## Slide 4: 60 Causal Features Across 11 Economic Groups
- Returns (`1d..126d`), Trend (`SMA20/50/200`, `252d drawdown`), Volatility (`RVol`, Parkinson, downside semi-dev), India VIX & VRP.
- Breadth surrogates across 8 NSE sectors, Macro (`term_spread`, `real_rate`, `usdinr`, `brent`), Flows (`FII/DII` proxies, `absorption_ratio`), Cap-tier spreads, Global correlations.
- **Topological Data Analysis (TDA):** Exact Vietoris-Rips $H_0$ persistence via Kruskal MST + $H_1$ cycle energy.
- **Sector Graph Stats:** Density, mean edge weight, spectral radius, Fiedler algebraic connectivity.

---

## Slide 5: Pre-Registered Evaluation & Walk-Forward Labels
- Protocol frozen in `configs/eval.yaml` before inspecting OOF results; **final 15 months reserved** as single-touch holdout.
- **Primary Metric:** Ordinal Ranked Probability Score (RPS, normalized by $K-1$); tie-break Log-Loss; skill vs climatology & causal persistence.
- **Walk-Forward Labels:** 5-state Gaussian HMM fit inside expanding windows, **forward-only filtered** (`P(s_t | x_{1:t})`) — achieving **85.7% Risk-Off** in March 2020 and **100% Late-Cycle/Risk-On** in Jan–Feb 2020.

---

## Slide 6: Classical HMM & Duration Diagnostics
- 5-state multivariate Gaussian HMM compared against $K \in \{3, 5, 7\}$ via AIC/BIC.
- **Markov Duration Test:** Empirical dwell times tested against geometric $1/(1 - A_{kk})$ via Kolmogorov-Smirnov test and compared with Negative Binomial (HSMM-style) fits.
- Complemented by 3-regime `statsmodels.MarkovRegression` with switching variance.

---

## Slide 7: Marginalized Bayesian HMM (NumPyro + JAX)
- Latent discrete states **marginalized out exactly** via `jax.lax.scan` forward algorithm (avoiding discrete NUTS mixing failure).
- Sticky Dirichlet transition priors (`diag=10, off=1`) + non-centered ordered emission priors.
- Full posterior credible bands over regime probabilities, transition matrix, and expected durations, with strict ArviZ diagnostics (`R-hat < 1.01`, `ESS > 400`, `0` divergences).

---

## Slide 8: Bayesian Regime-Switching VAR(1)
- Joint multivariate dynamics across equity return, volatility, breadth, institutional flows, INR, and gilt yields.
- LKJ Cholesky regime-specific covariances and shrinkage VAR(1) matrices `A_k ~ Normal(0, 0.2)`.
- **Regime-Conditional Impulse Responses (IRFs):** Orthogonalized 1-SD FII-outflow shock over 20 days contrasting Risk-Off vs Risk-On transmission.

---

## Slide 9: Bayesian Deep Learning & Uncertainty Decomposition
- Three architectures trained walk-forward with chronological early stopping and `WindowScaler`:
  1. **MC Dropout MLP** (200 stochastic passes)
  2. **Variational Bayes-by-Backprop BNN** (local reparameterization, KL=1/N)
  3. **Deep Ensemble** (M=10 seeds)
- **Proper Decomposition:** Epistemic (Mutual Information) vs Aleatoric (Expected Entropy) + KernelSHAP milestone attributions.

---

## Slide 10: Time-Series Foundation Models
- Rolling 252-day causal windows (stride 5) embedded with **Chronos-T5-Small** (encoder states) and **Chronos-Bolt-Tiny** (quantile forecast statistics).
- **Linear Probes:** Chronos-T5-Small embeddings achieve **$R^2 = 0.408$** on out-of-sample 63-day returns.
- **Sample-Efficiency Study:** Foundation PCA+MC heads vs from-scratch BDL across `{10, 25, 50, 100}%` training fractions.

---

## Slide 11: Dynamic Ensembling & RegimeContract
- Strictly causal **Dynamic BMA** (exponentially weighted OOF log-likelihood, 126d half-life) and **Expanding Simplex Stacking** (quarterly refits).
- Evaluated against every member with HAC-corrected **Diebold-Mariano tests** and **ArviZ WAIC/PSIS-LOO**.
- Outputs validated via Pydantic `RegimeContract` schema (`regime_probs`, `conformal_set`, `epistemic`, `aleatoric`, `health_flags`, `conviction`).

---

## Slide 12: Two-Speed Online Inference (PF & BOCPD)
- **Fast Speed (Daily):** Vectorized 6,000-particle Bootstrap Particle Filter (Student-t df=6, systematic resampling, mean ESS=4,198) + Dirichlet streaming transition updates.
- **Changepoint Detection:** Exact Student-t Normal-Gamma BOCPD (`hazard=1/200`, `thr=0.35`) detects **2018 IL&FS in 5 trading days** and **2020 COVID in 4 trading days**.
- **Reconciliation:** Online-vs-batch TVD gap = `0.0166` (well below calibrated retrain threshold `0.1565`).

---

## Slide 13: Conformal Prediction & Calibration Evidence
- Post-hoc temperature scaling + **Split LAC**, **APS**, **Mondrian** (class-conditional), and **Adaptive Conformal Inference (ACI)** across $\gamma \in \{0.005, 0.01, 0.02\}$.
- ACI dynamically adapts $\alpha_t$ under regime shift to maintain empirical coverage near the **90% target** with rolling 252-day coverage tracking.
- Converts conformal set size into bounded **Conviction** $\in [0, 1]$.

---

## Slide 14: Case Studies (2013, 2016, 2018, 2020, 2024)
- +/-90-day quantitative replays across **2013 Taper Tantrum**, **2016 Demonetisation**, **2018 IL&FS**, **2020 COVID Crash**, and **2024 Election**.
- Each episode evaluates Buy-and-Hold vs Static 80/20 vs Regime Overlay + a tested episode-specific adaptation (e.g., BOCPD-triggered defensive tilt in 2020).

---

## Slide 15: Out-of-Sample Backtest, Monte Carlo & Overfitting Checks
- **2019–2024 Backtest:** Realistic Indian costs (15 bps one-way + 5 bps slippage), fractional Kelly, hysteresis (`0.60/0.40`), `1.5%` no-trade band, and event haircuts.
- **Overfitting Controls:** Bailey–Lopez de Prado **Deflated Sharpe Ratio** using exact `experiment_log.csv` trial count + **CSCV PBO** ($S=16$).
- **Posterior Monte Carlo:** 10,000 paths (252d) propagating parameter uncertainty with VaR/CVaR and conditional Risk-Off drawdown statements.

---

## Slide 16: Governance, Monitoring & R Cross-Validation
- **Monitoring:** Feature PSI drift alarms (`> 0.25`), dominant-regime flip rate, and 4-signal `retraining_trigger()`.
- **Reproducibility:** Deterministic `reproduce_call.py --date` passes within `1e-6`; champion-challenger `promote.py` gate.
- **R Cross-Check:** Parallel R codebase (`depmixS4`, `MSwM`, `Stan`, `changepoint`, `conformal`) + automated comparison harness (`BLOCKERS.md` B-3 for local R runtime).

---

## Slide 17: "Regime Lab" Gamification Concept & Limitations
- **Regime Lab:** Interactive analyst training module scoring probabilistic calibration (RPS), conformal efficiency, and crisis drawdown management across historical Indian market episodes.
- **Honest Limitations:** Pre-2012 gilt yield splice & FII/breadth proxies (`BLOCKERS.md` B-1); univariate/low-K Bayesian fallbacks for CPU tractability; BDL static-window vs 1-day persistence.

---

## Slide 18: Next Steps & Production Roadmap
- Drop historical FII/DII CSV into `data/raw/manual/` and execute `make data features` to replace flow proxy.
- Run `scripts/crosscheck.py` in an R-enabled environment to complete live Python-vs-R tolerance verification.
- Evaluate final 15-month holdout (`2025-09` to `2026-12`) **once** post `freeze-v1` tag, record demo video, and package `make submission`.
