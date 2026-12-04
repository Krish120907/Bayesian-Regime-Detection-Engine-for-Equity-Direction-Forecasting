# AGENT_GUIDE.md: Autonomous Execution Guide
## Project: Bayesian Regime Detection Engine for Indian Equity Direction Forecasting (Zetheta)

> **How to use this file:** Put it in the repo root (rename to `AGENTS.md` or `CLAUDE.md` if your tool auto-loads one of those). Read it fully at the start of every session. The human owner (Krish) wants to be involved as little as possible, so this guide tells you what to do, how to decide, how to test, how to recover, and the short list of things only the human can do.

---

## 0. Mission and Non-Negotiables

**Mission:** Build, validate, document and package a Bayesian regime-detection engine that outputs calibrated, explainable, audit-defensible probabilities over five Indian equity regimes, wrapped in conformal prediction, driving a backtested allocation overlay. Deliver all six Zetheta deliverables.

**Regimes (ordinal, low to high):** `0=Risk-Off, 1=Post-Shock, 2=Transitional, 3=Late-Cycle, 4=Risk-On` (this is the order used for RPS).

**Non-negotiable rules**
1. **Never fabricate results.** Every number, table, plot and claim in any report must come from code that actually ran in this repo on real (or clearly labelled proxy) data. If something fails, report the failure honestly.
2. **No look-ahead leakage.** Features are lagged by true availability; scalers fit on train windows only; HMM-decoded labels are generated inside each walk-forward training window only.
3. **Direction over price.** No point price forecasts anywhere. Outputs are probabilities with uncertainty.
4. **Every model is logged** (MLflow) with calibration and diagnostic metrics before it can enter the ensemble.
5. **Every Bayesian model passes diagnostics:** R-hat < 1.01, adequate ESS (bulk and tail > 400 per parameter as a floor), zero divergences after tuning. If not, fix the model; do not just lower the bar. If it still fails after the retry budget (section 6), document it and mark the model `DIAGNOSTICS_FAILED` (it may not enter the ensemble).
6. **Reproducibility:** fixed seeds, pinned dependencies, data snapshot hashes recorded in every run.
7. **Honest limitations:** if data is a proxy, if a model is under-converged, or if the ensemble does not beat a member, say so in the report. Honest reporting is scored; hidden failures are penalised.
8. **Do not leak the owner's secrets** (API keys, tokens). Use `.env` (git-ignored).

---

## 1. Operating Protocol (How You Work Autonomously)

### 1.1 Session start ritual (every session)
1. Read this file.
2. Read `PROGRESS.md` (state of work), `DECISIONS.md` (choices already made), `BLOCKERS.md` (open human-only items).
3. Run `make status` (see 3.4) to see which stages pass their acceptance tests.
4. Pick the **first stage whose acceptance test is red** whose dependencies are green. Work on it.

### 1.2 Work loop (per task)
```
plan (3-6 lines in PROGRESS.md) -> implement -> unit tests -> run on real data ->
log to MLflow -> check acceptance test -> commit -> update PROGRESS.md
```
- Commit after every passing sub-task with message format: `[WSx] short description (metrics: ...)`.
- Keep tasks small enough that each finishes in one working block. If a task grows, split it and record in PROGRESS.md.

### 1.3 Session end ritual
1. Update `PROGRESS.md`: done / in progress / next / known issues.
2. Update `DECISIONS.md` if you made any non-obvious choice (why, alternatives, consequence).
3. Commit and push (to the private repo).
4. If you hit a human-only blocker, append to `BLOCKERS.md` with exactly what is needed and how to do it in under 5 steps.

### 1.4 Decision rule: when to ask the human vs decide yourself
**Decide yourself (and log in DECISIONS.md):** library choices, hyperparameters, priors, feature definitions, proxies for missing data, model sizes, plotting style, code structure, test design, reasonable interpretations of ambiguous brief text.

**Ask the human only for (batch these into BLOCKERS.md; keep working on other stages meanwhile):**
- Credentials / paid data access / accounts you cannot create.
- Uploading files to the Zetheta shared drive, transferring GitHub ownership, recording the video, submitting forms.
- A decision that is irreversible or costs real money.
- Anything involving legal/compliance judgement on the Zetheta template or CIN requirements you cannot read.

Never stop all progress waiting for the human. Work around blockers using the fallback policies below.

---

## 2. Environment and Setup (Stage S0)

### 2.1 Environment
```bash
conda create -n regime python=3.10 -y
conda activate regime
pip install numpy pandas scipy scikit-learn matplotlib seaborn plotly pyarrow
pip install hmmlearn statsmodels pymc numpyro arviz
pip install tensorflow tensorflow-probability torch torch_geometric
pip install chronos-forecasting timesfm
pip install giotto-tda shap mapie crepes filterpy ruptures
pip install yfinance requests beautifulsoup4 mlflow dvc pydantic jinja2 pytest pyyaml python-dotenv jupyter
pip freeze > requirements.lock.txt
```
**Compatibility policy:** some packages (tensorflow-probability, timesfm, giotto-tda, torch_geometric) conflict easily. If installing everything in one env fails:
1. Use **two environments**: `regime` (PyMC/NumPyro/hmmlearn/sklearn/statsmodels/ArviZ/MAPIE/ruptures/SHAP/TFP) and `regime-fm` (torch, chronos, timesfm, torch_geometric, gtda). Exchange data between them via parquet/npy files in `data/interim/`.
2. If TFP conflicts with the TF/Keras version, implement the variational BNN in **PyTorch** (Bayes-by-Backprop with local reparameterisation) or **NumPyro** instead. Log this decision.
3. If `gtda` fails to build, use `ripser` or `gudhi` for persistent homology.
4. If `timesfm` fails, use Lag-Llama or Moirai (the brief only requires Chronos plus one more).

### 2.2 Repo structure (create exactly this)
```
regime-engine/
├── AGENT_GUIDE.md  PROGRESS.md  DECISIONS.md  BLOCKERS.md  README.md  Makefile
├── .env.example  .gitignore  requirements.lock.txt  environment.yml
├── configs/        data.yaml  features.yaml  models.yaml  eval.yaml  overlay.yaml  release_lags.yaml
├── data/           raw/  interim/  processed/  snapshots/        (git-ignored; DVC or hash manifest)
├── src/regime/
│   ├── data/       ingest_*.py  calendar.py  pit.py  quality.py  snapshot.py
│   ├── features/   returns.py trend.py vol.py vix.py breadth.py macro.py flow.py capseg.py tda.py gnn.py registry.py build.py
│   ├── labels/     hmm_labels.py  mapping.py  stability.py
│   ├── models/     hmm.py  msreg.py  bayes_hmm.py  rsvar.py  bdl.py  foundation.py  heads.py
│   ├── ensemble/   oof.py  bma.py  stacking.py  selection.py  contract.py
│   ├── online/     particle_filter.py  bocpd.py  streaming.py  reconcile.py
│   ├── conformal/  split.py  aps.py  aci.py  enbpi.py  mondrian.py  diagnostics.py
│   ├── evaluation/ scoring.py  skill.py  calibration.py  splits.py  walk_forward.py
│   ├── backtest/   mc_engine.py  overlay.py  engine.py  costs.py  overfit.py  ic_artefact.py  scenarios.py
│   ├── explain/    shap_explain.py  perm_importance.py  psi.py  stability.py
│   └── utils/      seeds.py  logging.py  mlflow_utils.py  registry.py
├── tests/          test_pit.py test_features.py test_scoring.py test_conformal.py test_hmm.py ...
├── notebooks/      01_eda.ipynb ... (thin; logic lives in src/)
├── r/              hmm.R  msw.R  bayes.R  changepoint.R  conformal.R  crosscheck.R
├── reports/        main_report/  model_card/  validation_pack/  case_studies/  figures/  tables/
├── slides/         deck.md (+ exported pptx/pdf)
└── scripts/        run_all.py  nightly_batch.py  online_loop.py  make_ic_artefact.py
```

### 2.3 Mandatory scaffolding (do before modelling)
- `src/regime/utils/seeds.py`: single `set_all_seeds(seed=42)`.
- `mlflow_utils.log_model_run(...)`: standard schema: `model_name, version, data_snapshot_hash, git_commit, priors, hyperparams, diagnostics (rhat_max, ess_min, n_divergences), metrics (rps, logloss, brier, ece, coverage), ensemble_weight`.
- `utils/registry.py`: writes `registry/<model>/<version>.json` (immutable) with all the above.
- **Experiment counter:** `reports/tables/experiment_log.csv`: append one row for **every** configuration tried (features set, prior set, tilt rule, etc.), including failures. Used later for Deflated Sharpe and PBO.
- `Makefile` targets: `make setup data features labels models ensemble conformal online backtest report test status all`.
- `make status` runs `pytest -m acceptance` and prints a table of stage -> PASS/FAIL.

**S0 acceptance:** fresh clone + `make setup` works; `pytest` runs; one dummy MLflow run is logged.

---

## 3. Stage Specifications

Each stage below defines: **Build**, **Tests (acceptance)**, **Outputs**, **Fallbacks**. Tests marked `@pytest.mark.acceptance` feed `make status`.

### 3.1 Stage S1: Data Engineering (WS1)

**Build**
1. Ingest scripts, each caching raw data to `data/raw/<source>/` with a timestamp:
   - **Prices/VIX/FX (yfinance):** Nifty 50, Nifty Midcap 100, Nifty Smallcap 100, India VIX, USD/INR, Brent, DXY, US 10Y, gold. **Verify ticker symbols by testing them** (candidates: `^NSEI`, `^INDIAVIX`, `INR=X`, `BZ=F`, `DX-Y.NYB`, `^TNX`, `GC=F`; for midcap/smallcap indices, try NSE index CSVs or Yahoo symbols and confirm the series is the correct index by checking known levels/dates). Log verified tickers in `configs/data.yaml`.
   - **NSE indices / Bhavcopy / index PE-PB:** NSE website CSVs (may need browser-like headers; respect rate limits).
   - **RBI DBIE:** repo rate, gilt yields, CRR. **AMFI:** monthly SIP totals. **MOSPI:** CPI/IIP/GDP.
   - **FII/DII daily flows:** try NSE/NSDL sources. This history is the hardest to get.
2. `calendar.py`: build the NSE trading calendar from the Nifty price index dates (the set of sessions where Nifty traded). Reindex all series to it.
3. `pit.py`: apply `configs/release_lags.yaml` (feature -> lag in trading days). Examples: daily market data lag 0 for EOD-known-at-close features used for next-day decisions; macro monthly prints lag to actual release date (approximate with conservative lags: CPI about 12 days after month-end, IIP about 42 days, PMI about 1-3 days after month-end, SIP totals about 5-10 days after month-end). Document as approximations.
4. `quality.py`: missing %, gaps vs calendar, outliers (|return| > 15%), stale-price runs, duplicate dates; write `reports/tables/data_quality.csv` and a markdown summary.
5. `snapshot.py`: hash the processed dataset (sha256 of canonical parquet bytes) -> `data/snapshots/<hash>.json` with source versions and download timestamps.
6. Coverage target: **2007-present** (15+ years minimum). If a series starts later, document and mask it explicitly (do not backfill with fake values).

**Tests**
- `test_calendar`: all processed frames share the same index equal to the NSE sessions.
- `test_pit`: for every lagged feature, `shift` leakage test: correlation of feature_t with future returns computed with the lag removed must not be used anywhere; plus assert `release_lags.yaml` covers every non-daily column.
- `test_no_ffill_returns`: returns/flows are never forward-filled.
- `test_snapshot_reproducible`: rebuilding processed data from raw gives the same hash.
- Acceptance: required columns (Nifty, VIX, USDINR, Gilt10Y) have coverage >= 95% from 2008 onward.

**Fallbacks (important for autonomy)**
- *If FII/DII history is unavailable:* build a documented **proxy** (e.g. from NSE daily cash-market provisional data scraped for the available window; for earlier years use a proxy such as sign/size of USDINR and index-flow residual). Mark `flow_proxy=True` and reduce reliance on flow features in earlier periods via masking. Add an item to `BLOCKERS.md`: "If you have a FII/DII CSV (date, FII net, DII net), place it at `data/raw/manual/fii_dii.csv`." Continue without waiting.
- *If breadth (advances/declines, % above DMA) is unavailable:* reconstruct from Nifty 500/Bhavcopy constituents if obtainable; else use a proxy built from index-level breadth surrogates (e.g. midcap/smallcap relative momentum, equal-weight vs cap-weight spread) and label as proxy.
- *If the network is blocked:* generate a **clearly labelled synthetic dataset** (`SYNTHETIC=True` in every figure title and report section) with regime-switching dynamics so the entire pipeline can be built and tested; swap in real data once available. Never present synthetic results as real.

**Outputs:** `data/processed/market_daily.parquet`, `data_quality.csv`, `snapshots/*.json`, `notebooks/01_eda.ipynb` (descriptive stats by cap segment, rolling correlations).

---

### 3.2 Stage S2: Feature Engineering (WS2)

**Build:** implement as pure functions with a registry (`registry.py`), each feature carrying: `name, group, description, economic_rationale, regime_informed, release_lag, version`.

**Groups and minimum feature count (target 35+):**
- Returns (4+), trend (3+), volatility (4+), VIX (3+), breadth (3+), macro (6+: gilt change, INR change, credit spread, real-rate proxy, repo stance proxy, crude change), flow (5+: FII/DII 5d sums, flow balance, FPI z-score 60d, SIP momentum, absorption ratio), cap-segmented (4+: mid-large, small-large relative returns, valuation z), global (3+: US10Y, DXY, Brent).
- **TDA features:** rolling correlation matrices across a small panel (e.g. 8-12 sector/cap indices); Vietoris-Rips persistence; persistence landscape or summary stats (total persistence, entropy, max lifetime) for H0/H1. Use a 60-day rolling window; compute at stride 1-5 days and forward-fill within stride. Keep it fast.
- **GNN features:** a small GCN (2 layers) over a sector graph (edges = rolling correlations > threshold); output a daily 8-16-dim embedding. Train unsupervised (reconstruct next-day sector returns) **within train windows only**, then freeze. If this is unstable or slow, fall back to a simplified graph statistic set (centrality, mean edge weight, graph density) and note it in DECISIONS.md.

**Rules**
- Fit all scalers inside walk-forward train windows (provide a `WindowScaler` class).
- No feature may use data after `t` (tests enforce this).

**Tests**
- `test_feature_causality`: for each feature, recompute using data truncated at `t` for random `t` samples; value must equal the full-data value at `t`.
- `test_feature_registry_complete`: every column has rationale/lag/version.
- Acceptance: >= 30 features, NaN fraction after warm-up < 2%.

**Outputs:** `data/processed/features.parquet`, `reports/tables/feature_registry.csv`, notebook with feature plots overlaid with 2008, 2013, 2018, 2020, 2024 markers.

---

### 3.3 Stage S3: Evaluation Framework and Labels (WS3 + WS11), build **before** models

**Build evaluation first** (`src/regime/evaluation/`):
- `scoring.py`: log loss, Brier, **RPS (ordinal, normalised by K-1)**, ECE, Murphy decomposition (per-regime one-vs-rest), CRPS (if needed).
- `skill.py`: skill score vs **climatology** (expanding-window base rates, computed only from training data) and vs **persistence** (previous-day decoded regime as one-hot, smoothed slightly with epsilon).
- `splits.py`: `purged_kfold`, `walk_forward` (expanding and rolling variants), with `label_horizon=21`, `embargo=10` defaults.
- **Pre-register the protocol** in `configs/eval.yaml` **before** viewing any out-of-sample results: split dates, horizons, primary metric (RPS), tie-break (log loss), holdout (**final 15 months reserved; touched exactly once in Stage S11**).
- Define the **prediction target:** nowcast of the current regime and a 21-day-ahead regime probability. Models output both if feasible; primary reported target = current-regime posterior filtered at time t (no future info) plus 21-day-ahead forward probability.

**Labels (`src/regime/labels/`)**
- `hmm_labels.py`: for each walk-forward window, fit a 5-state Gaussian HMM (multiple seeds, keep best log-likelihood), decode with the **filtered** (forward-only) probabilities for evaluation labels (smoothed only for in-window supervised training labels).
- `mapping.py`: map states to regime names using multi-feature signatures (mean return, vol, optionally VIX/breadth), ordered per the ordinal scale. Do not rely on the brief's simple sort alone: validate with an episode check (see test).
- `stability.py`: permutation/label-flip rate between consecutive refits (Hungarian matching on state means); report the flip rate.

**Tests**
- `test_scoring`: perfect forecast RPS = 0; uniform forecast RPS matches the analytical value; log loss/Brier match sklearn.
- `test_rps_ordinal`: predicting adjacent regime scores better than distant regime.
- `test_skill`: persistence reference computed with no future info.
- `test_label_no_leak`: labels in window w use only data up to window end.
- `test_label_episode_sanity`: on real data, mapped Risk-Off share in March 2020 > 60% and Risk-On share in Jan-Feb 2020 > 50% (adjust if HMM mapping legitimately differs, and log).

---

### 3.4 Stage S4: Classical Models (WS4)

**Build**
1. `hmm.py`: 5-state Gaussian HMM (hmmlearn). Multi-feature version (returns + vol + VIX change + breadth) as well as univariate-return version. Compare 3/5/7 states by BIC/AIC. Use 20 random restarts, keep best. Output: filtered/smoothed probs, transition matrix, durations, stickiness.
2. **Duration test:** fit the empirical regime-duration histogram; chi-square/KS test vs geometric; if rejected (p<0.05), implement a negative-binomial HSMM-style duration check (can be a post-hoc duration-augmented model) and document the evidence (this is explicitly scored).
3. `msreg.py`: statsmodels `MarkovRegression`, 3 regimes, switching variance.
4. `bayes_hmm.py` (**important implementation notes**):
   - **Do not sample discrete latent states with NUTS** (the brief's sample using `pm.Categorical` per timestep samples poorly). Instead **marginalise the latent chain** with a forward-algorithm log-likelihood (`pm.Potential` using `pytensor.scan`), or use `pymc-extras` HMM utilities if available, or implement in **NumPyro** with `jax.lax.scan`.
   - Priors: sticky Dirichlet rows (diag 8-12, off-diag 1), `mu ~ Normal(0, 0.02)` ordered via `pm.distributions.transforms.ordered`, `sigma ~ HalfNormal(0.03)`.
   - Sample: 4 chains, 2000 draws, 1000 tune, `target_accept=0.95` (adjust as needed within retry budget).
   - After sampling, compute **smoothed state probabilities per posterior draw** (forward-backward) to produce credible bands on regime probabilities, plus posterior over transition matrix and expected durations.
   - Use a **filtered** version with posterior-mean parameters for walk-forward evaluation (avoid refitting MCMC every fold: refit on a coarse schedule, e.g. every 12 months, and use fixed-parameter filtering between).
   - Save ArviZ `InferenceData` to `models/artifacts/` with log-likelihood group for WAIC/LOO.
5. Optional (only after everything else is green): sticky HDP-HMM approximation (large K truncation), hierarchical pooling across large/mid/small.

**Tests**
- `test_hmm_recovers_synthetic`: simulate a 3-state HMM with known parameters; recover means within tolerance and state sequence accuracy > 80%.
- `test_bayes_hmm_synthetic`: Bayesian HMM recovers the synthetic parameters (posterior 94% HDI contains truth for most params) with R-hat < 1.01.
- Acceptance: Bayesian HMM on real data has `rhat_max < 1.01`, `ess_bulk_min > 400`, `divergences == 0`.

**Outputs:** transition matrices, duration plots, BIC table, diagnostic report (`reports/validation_pack/bayes_hmm_diagnostics.md`), regime-overlay plots on Nifty.

---

### 3.5 Stage S5: Bayesian RS-VAR (WS5)

**Build**
- State vector `y_t` (6-8 vars, standardised): Nifty return, realised vol (or log VIX), breadth, FII flow (z), DII flow (z), INR change, gilt change, optionally mid-large spread.
- Model: regime-specific intercept `c_k`, VAR(1) matrix `A_k`, covariance via LKJ Cholesky `L_k`; sticky Dirichlet transition prior; marginalised forward-algorithm likelihood (PyMC `scan` or NumPyro `scan`). **`pm.HiddenMarkovChain` does not exist in standard PyMC 5**: do not rely on it.
- **Staged build to control risk:**
  1. K=2, d=3 on synthetic data (test recovery).
  2. K=3, d=4 on real data.
  3. K=5, d=6-8 with tighter priors (shrink A_k toward 0 with `Normal(0, 0.2)`; stationarity soft-constraint).
- Sampling: NumPyro NUTS is usually 5-20x faster; prefer it for this model. 4 chains, 1500 warmup, 1500 draws, `target_accept=0.95`.
- Outputs to compute: smoothed regime probabilities with credible bands; posterior regime covariances with credible intervals; **regime-conditional impulse responses** (orthogonalised via Cholesky; one-SD FII-outflow shock; 20-day horizon; posterior bands), compare Risk-Off vs Risk-On.
- **Filtered probabilities** with fixed posterior-mean parameters are what feed the ensemble OOF (refit schedule as in S4).

**Tests**
- `test_rsvar_synthetic`: parameter recovery on simulated data.
- Acceptance: diagnostics pass on the final model; impulse response plot generated; Risk-Off response differs from Risk-On with credible intervals reported (if they don't differ, report that honestly).

**Fallback:** if K=5 won't converge within the retry budget, ship the best converged K (3 or 4) and document, plus map to the five-regime scale via an auxiliary mapping documented in the model card. Mark limitations.

---

### 3.6 Stage S6: Bayesian Deep Learning (WS6)

**Build** (`bdl.py`)
- Inputs: standardised features (window-scaled). Output: 5-class softmax for the **21-day-ahead** and **current** regime (two heads or two models).
- Variants: (a) **MC Dropout** (rate 0.2-0.3, 200 samples), (b) **variational BNN** (TFP DenseFlipout, or PyTorch Bayes-by-Backprop; KL weight 1/N), (c) **deep ensemble** (M=10; different seeds; optionally adversarial/bagging variation).
- Class imbalance: class-weighted cross-entropy; also report accuracy for context but select by RPS.
- Train inside walk-forward windows (expanding), with a validation tail in each train window for early stopping (chronologically last 15%, no shuffling).
- Uncertainty: epistemic (variance across samples/members of the probability vector, mutual information) and aleatoric (mean predictive entropy). Use the **mutual-information / expected-entropy** decomposition (more principled than the brief's std-based sample) and note the brief's formulas in the report appendix.
- SHAP: KernelSHAP/DeepExplainer on ~10 selected dates (2013-08, 2018-09, 2020-03, 2024-06, plus 6 random); limited background set (100 samples).

**Tests**
- `test_bdl_shapes`, `test_bdl_probs_sum_to_one`, `test_bdl_seed_reproducible`.
- Acceptance: at least one BDL variant has out-of-sample RPS skill > 0 vs persistence **or** a documented honest failure with diagnosis; epistemic/aleatoric decomposition produced; models logged.

---

### 3.7 Stage S7: Foundation Models (WS7)

**Build** (`foundation.py`, `heads.py`), run in `regime-fm` env if split.
- **Windows:** rolling 252-day windows of returns (and optionally of standardised VIX/breadth as separate series, each embedded and concatenated). Stride 1 if compute allows; otherwise stride 5 and forward-fill to daily (document; it is causal as long as embeddings at day t use only data up to t).
- **Chronos** (`amazon/chronos-t5-small` first to validate, then `-base` if GPU/time allows): mean-pool encoder embeddings. Cache to `data/interim/emb_chronos_*.npy` with a manifest (model id, window, stride, date index).
- **Second model:** TimesFM, or Lag-Llama/Moirai if install is difficult. For forecasting-type models, use hidden-state embeddings if exposed; otherwise use predicted quantiles/forecast statistics (quantile spread, forecast mean, skew) as features.
- **Bayesian head:** MC Dropout or small deep ensemble on frozen embeddings (low-dim projection via PCA to 32-64 dims fit on train windows only).
- **Sample-efficiency study:** training fractions {10, 25, 50, 100}% of the training window (use the most recent contiguous chunk, not random), 3 seeds each; plot RPS vs fraction for: each foundation hybrid vs from-scratch BDL.
- **Diagnostics (one per model, required):** embedding PCA/UMAP coloured by decoded regime; linear probe predicting realised vol and 63-day return from the embedding (report R²).

**Compute policy**
- Check GPU: `torch.cuda.is_available()`. If no GPU: use smallest checkpoints, stride 5, fewer windows, and document. If a free hosted GPU (Colab/Kaggle) would materially help, add one entry to `BLOCKERS.md` with exact steps and the notebook to run (`scripts/colab_embed.ipynb`); meanwhile continue with CPU-sized variant so the pipeline is never blocked.

**Tests**
- `test_embedding_causality`: embedding at day t unchanged when future data is truncated.
- `test_embedding_cache_alignment`: embedding index aligns with the feature index.
- Acceptance: >= 2 foundation models embedded; heads logged; sample-efficiency plot and table produced.

---

### 3.8 Stage S8: Ensembling and Selection (WS8)

**Build**
1. `oof.py`: produce an aligned tensor of out-of-fold **filtered** probabilities `(M, N, K)` for members: HMM, Bayesian HMM, RS-VAR, best BDL, foundation heads (each model separately). All members must use the **same date index and fold boundaries**, strictly walk-forward.
2. `bma.py`: weights from rolling out-of-sample predictive log-likelihood (e.g. exponentially weighted, half-life 126 days), stabilised with a temperature parameter and a floor weight.
3. `stacking.py`: simplex-constrained weights minimising cross-entropy (or RPS) on past OOF data only, re-estimated on an expanding schedule (e.g. quarterly), never using future rows. Also try a regime-dependent stacking variant (weights vary by volatility bucket) and compare.
4. `selection.py`: ArviZ WAIC and PSIS-LOO for Bayesian members (HMM, RS-VAR); table with `elpd`, `se`, `dse`, `weight`.
5. **Ensemble must beat every member** on out-of-sample RPS and calibrated log-likelihood (after conformal calibration). If not: run the diagnostic checklist: (a) correlation between member errors, (b) leakage in stacking, (c) one dominant model. Report which applies. Try adding diversity (e.g. different feature subsets, a deep-ensemble member, a simple logistic baseline) before declaring failure.
6. `contract.py`: Pydantic model `RegimeContract` with fields: `date, regime_probs[5], conformal_set, conformal_lower/upper per regime, dominant_model, dominant_weight, epistemic, aleatoric, health_flags{bocpd, recon_gap, psi_max, ood}, model_versions, data_snapshot_hash, inference_timestamp, conviction`. Write daily outputs as parquet in the A11.2 schema and JSON per day.

**Tests**
- `test_weights_simplex`, `test_stacking_no_future`, `test_contract_schema`, `test_contract_roundtrip`.
- Acceptance: ensemble RPS < min(member RPS) with a paired test (Diebold-Mariano on RPS differences, HAC-corrected) reported, or an honest diagnosis.

---

### 3.9 Stage S9: Sequential and Online Inference (WS9)

**Build**
- `particle_filter.py`: **vectorised** bootstrap PF (use cumulative-sum categorical sampling; no Python loops over particles), 5,000+ particles, systematic resampling (not multinomial), ESS monitoring; Student-t emission option (heavy tails). Uses HMM/Bayesian HMM posterior-mean parameters.
- `bocpd.py`: Adams-MacKay with Normal-Gamma and the **Student-t predictive** (the brief's sample uses a normal approximation; implement the proper t). Vectorised; truncate run lengths at 300 for speed. Inputs: standardised returns and a 2-3-dim feature vector variant if time allows.
- **Hazard tuning:** grid over hazard `1/50 ... 1/500`. Objective: detect 2018-09 (IL&FS) and 2020-02/03 (COVID) within <= 10 trading days; minimise false-positive rate on 2019 (define alarm = P(run length <= 5) > threshold; report FP per year). Select via a pre-declared rule and log all grid results to the experiment log.
- `streaming.py`: Dirichlet/Beta streaming updates of transition counts using the filtered regime sequence (soft counts).
- `reconcile.py`: online-vs-batch gap = mean total variation distance between online filtered probs and last-batch filtered probs on the overlap window (last 20 days). Choose the retrain threshold from the empirical distribution of the gap on a held-out month; report.
- `scripts/nightly_batch.py` and `scripts/online_loop.py`: demonstrate the **two-speed** design end-to-end on a streamed historical day (replay a held-out week one day at a time).

**Tests**
- `test_pf_matches_forward_algorithm`: PF posterior approximates exact forward-filter probabilities (mean abs error < 0.03 with 10k particles) on a synthetic HMM.
- `test_bocpd_synthetic_changepoint`: fires within 5 steps of a known mean-shift; low FP rate on stationary data.
- Acceptance: BOCPD fires on 2018 and 2020 breaks (report lag in trading days) and FP-rate on 2019 reported.

---

### 3.10 Stage S10: Conformal Prediction and Calibration (WS10)

**Build**
- `split.py` (LAC score) and `aps.py` (randomised and non-randomised variants). Calibration set: the **most recent contiguous block** before the evaluation block (e.g. 250 days), never random.
- **Shift-robust:** implement **ACI** (online alpha update, gamma in {0.005, 0.01, 0.02}; pick by past coverage stability) **and** **Mondrian (class-conditional)**; add EnbPI if time allows.
- Calibration diagnostics (`diagnostics.py`): reliability diagrams (per-regime one-vs-rest and top-label), ECE (10 bins, plus adaptive equal-mass bins), Murphy decomposition.
- **Rolling 252-day empirical coverage** curves for: base model sets (e.g. probability >= threshold), split-conformal, ACI, Mondrian; include average set size (efficiency) and per-regime coverage.
- **Conviction** definition: `conviction = 1 - (|conformal_set| - 1)/(K - 1)`, clipped to [0,1]; document.
- Apply to every member and the ensemble. **Final ensemble probabilities are post-calibrated** (temperature scaling or isotonic on the calibration block, if it improves ECE out-of-sample) before conformalisation. Log both.

**Tests**
- `test_conformal_coverage_exchangeable`: on synthetic exchangeable data, empirical coverage >= 1-alpha - 0.02.
- `test_aci_tracks_target_under_shift`: on synthetic data with a distribution shift, long-run ACI miscoverage is within 0.02 of alpha.
- `test_mondrian_per_class`: per-class coverage >= 1-alpha - 0.05 where class count >= 30.
- Acceptance: on real out-of-sample data, ensemble ACI coverage within [0.85, 0.95] for a 0.90 target (or document honestly with diagnosis).

---

### 3.11 Stage S11: Backtest, Monte Carlo and IC Artefact (WS13) and Holdout

**Build**
- `mc_engine.py`: regime-conditioned Monte Carlo (10,000 paths, 252-day horizon) with posterior-parameter uncertainty (draw parameter sets from the Bayesian HMM/RS-VAR posterior, not just means). Output percentile paths, VaR/CVaR, and P(negative 1y return), P(drawdown worse than X), and the conditional statement "if transition to Risk-Off within 90 days (probability p), worst-case drawdown rises to d".
- `overlay.py`: sleeve = large-cap equity vs cash/liquid (and optionally a small mid-cap sleeve). Pipeline per day: ensemble probs -> mixture moments -> event-adjusted conviction (calendar of RBI/Budget/election dates in `configs/events.yaml`) -> fractional Kelly times conviction, clipped +/-10% -> hysteresis (0.60 enter / 0.40 exit) -> no-trade band (1.5%) -> turnover penalty -> long-only constraint. Parameters in `configs/overlay.yaml`.
- `costs.py`: Indian-realistic costs: transaction cost about 10-20 bps one-way for large-cap sleeves, impact add-on for mid/small (e.g. 30-60 bps scaled by trade size); include STT/stamp duty approximations; document assumptions.
- `engine.py`: backtest **2019-2024** (walk-forward OOF probabilities only). Metrics: annualised return, vol, Sharpe, **Information Ratio vs buy-and-hold Nifty**, tracking error, max drawdown, drawdown in the crisis windows, turnover, hit rates; split by **conviction tercile** and by **regime**.
- `overfit.py`: Deflated Sharpe Ratio using the **actual count** from `experiment_log.csv` (n_trials), Probability of Backtest Overfitting via CSCV (S=16 partitions) over the logged overlay configurations.
- **Crisis attribution:** contribution of 2020 Feb-Jun, 2018 Sep-Dec, 2013 Jun-Sep, 2024 Jun, rest-of-sample.
- `ic_artefact.py` and `scripts/make_ic_artefact.py`: Jinja2 template -> HTML and PDF containing: regime probabilities + conformal set, conviction, SHAP top-5 +/-, MC conditional statements, health flags, model versions, snapshot hash, code commit.
- `scenarios.py`: replay harness for the four Part-C episodes (2013, 2018, 2020, 2024; plus 2016-17 demonetisation if data permits).

**Holdout protocol (critical):** The final 15 months are evaluated **exactly once**, after all design choices are frozen and committed (`git tag freeze-v1`). Record the commit hash and the evaluation output; never retune after looking.

**Tests**
- `test_backtest_no_future`: signals at t only use data <= t (shift test).
- `test_costs_nonzero`, `test_turnover_bounds`, `test_dsr_monotone_in_trials`.
- Acceptance: backtest reports IR, TE, DSR, PBO, costs and crisis attribution; IC artefact generated for at least 3 dates.

---

### 3.12 Stage S12: Explainability, Monitoring and Governance (WS14)

**Build**
- `shap_explain.py`: top-5 positive/negative contributors per regime call; plain-language rationale line template (e.g. "Late-Cycle favoured mainly by breadth collapse (+0.12) and small-vs-large divergence (+0.08); VIX uptick adds (+0.03)").
- `perm_importance.py`: RPS-based permutation importance on walk-forward test blocks.
- `psi.py` and `stability.py`: PSI per feature vs the train distribution (alarm > 0.25); day-to-day dominant-regime flip rate; `retraining_trigger()` combining coverage shortfall, PSI, recon gap, BOCPD.
- **Registry and lineage:** every promoted model has an immutable registry JSON; every daily contract references versions and snapshot hash. A script `scripts/reproduce_call.py --date YYYY-MM-DD` must regenerate that day's contract and match the stored one (tolerance 1e-6 for deterministic parts).
- **Model card** (`reports/model_card/MODEL_CARD.md`): per model: purpose, inputs, priors, label policy, training window, diagnostics, calibration metrics, known limitations, intended use, risk tier, version.
- **Champion-challenger rule** implemented as `scripts/promote.py` (promotes only if the challenger beats the incumbent on out-of-sample RPS with significance).

**Acceptance:** `reproduce_call.py` passes for 3 dates; model card complete for all members.

---

### 3.13 Stage S13: R Codebase and Cross-Validation (WS15)

**Build (write each R script right after its Python counterpart, not at the end)**
- `hmm.R` (depmixS4 5-state), `msw.R` (MSwM), `bayes.R` (Stan or rstanarm/brms: a simple Bayesian HMM or Markov-switching model in Stan with marginalised forward algorithm), `changepoint.R` (bcp / changepoint), `conformal.R` (conformalInference or manual split-conformal implementation if the package is unavailable).
- `crosscheck.R` + `scripts/crosscheck.py`: export Python and R outputs to CSV; compare after Hungarian label alignment: (a) HMM filtered probabilities (mean abs diff < 0.05), (b) transition matrices (max abs diff < 0.05), (c) ECE (abs diff < 0.01), (d) VaR from the same simulated paths (abs diff < 0.1%).
- `reports/validation_pack/python_vs_r.md` lists tolerances, results and explained discrepancies.

**If R is unavailable in the environment:** install via conda (`r-base`, `r-depmixs4`, `r-tidyverse`, etc.) or use `rpy2`; add a `BLOCKERS.md` note only if installation truly fails, and meanwhile write the R scripts and the comparison harness anyway.

**Acceptance:** all tolerances met or deviations explained.

---

### 3.14 Stage S14: Case Studies (WS12)

**Build** (`reports/case_studies/`)
For each of **2020 COVID, 2018 IL&FS, 2013 Taper Tantrum, 2024 Election** (plus 2016-17 demonetisation as a short fifth case if data allows):
1. Timeline chart: Nifty/midcap/smallcap, VIX, FII flow, INR with event markers.
2. Ensemble regime probabilities with conformal sets across a +/-90 day window; BOCPD firing timeline and lag; detection lead/lag vs the Nifty drawdown.
3. Quantitative table: P&L of buy-and-hold vs static 80/20 vs regime overlay in the window (from the actual backtest or scenario replay; no invented numbers).
4. One proposed adaptation per episode (feature, prior, event-day rule), **tested** in the replay harness with before/after metrics.
5. Minimum 8 pages total with charts and tables.

**Acceptance:** all figures/tables are generated by `scripts/run_case_studies.py` from stored outputs.

---

### 3.15 Stage S15: Documentation and Packaging (WS16)

**Main report (>= 40 pages), built from templates + generated assets**
1. Executive summary and the "direction over price" thesis.
2. Data and point-in-time design (with data limitations and proxies).
3. Features and economic rationale.
4. Theory and derivations: Bayes, HMM forward/backward and Baum-Welch, Dirichlet-multinomial conjugacy, Bayesian HMM likelihood, RS-VAR, MC Dropout/variational/ensembles and the uncertainty decomposition, foundation-model heads, particle filter, BOCPD run-length recursion, BMA/stacking, conformal (split, APS, ACI, Mondrian) with proofs-sketches of coverage, proper scoring rules.
5. Results: model comparison tables (WAIC/LOO, RPS, log loss, Brier, ECE, skill vs climatology/persistence, DM tests).
6. Calibration and conformal coverage evidence (rolling coverage, per-regime coverage).
7. Online inference results (BOCPD hit rates and FP, reconciliation gap).
8. Case studies.
9. Backtest, MC, IC narrative (IR, TE, DSR, PBO, costs, crisis attribution).
10. Governance: lineage, monitoring, model card summary, limitations and failure modes.
11. Gamification concept (brief): "Regime Lab" levels and scoring mapped to what was built (reference framework only).
12. Appendices: reproducibility instructions, experiment log summary, AI-usage log.

**Format rules:** produce PDF **and** an editable format (DOCX or editable source). Footer on every page of every written deliverable: `CIN: U62012MH2023PTC410415` (and Strictly Private and Confidential per the brief's convention). If the official "standard Zetheta template" file is not in the repo, build to the closest structure (title block, section numbering, footer with CIN) and add a one-line BLOCKERS.md note: "If you have the official Zetheta template, drop it in `reports/template/` and run `make report`."

**Other deliverables**
- `slides/deck.md` -> **exactly 18 slides** (methodology, data, models, ensembling design, calibration evidence, online inference, case studies, backtest, governance, gamification, limitations, next steps). Export to PPTX and PDF.
- **Demo script:** `reports/demo_script.md`: 10-minute narration + exact commands for a live regime call from raw data -> features -> ensemble contract -> conformal set -> overlay tilt -> IC artefact. Make the demo runnable with one command: `python scripts/run_demo.py --date YYYY-MM-DD`. (The human records the video; see section 5.)
- README with architecture diagram, quickstart, results summary, reproduction steps.

**Acceptance:** `make report` builds the report, deck and artefacts from stored results; no placeholder text (`TODO`, `TBD`, `XXX`, `lorem`) remains (a test greps for it).

---

## 4. Code Standards

- Python 3.10, type hints on public functions, docstrings stating inputs, outputs, shapes and any causality guarantees.
- `black` + `ruff`; line length 100.
- No logic in notebooks; notebooks call `src/regime`.
- Config over hardcoding: priors, windows, hyperparameters in `configs/*.yaml`.
- Deterministic seeds; record seed in every MLflow run.
- All plots saved to `reports/figures/` with a consistent style; titles include dataset/period; add `SYNTHETIC` watermark if applicable.
- Logging via `logging`, not `print`, in library code.
- Tests: `pytest`; markers: `unit`, `acceptance`, `slow`. Keep `pytest -m "unit"` under 2 minutes.

### Known issues in the brief's sample code (fix when adapting; do not copy blindly)
| Brief snippet | Problem | Do this instead |
|---|---|---|
| Bayesian HMM with `pm.Categorical` states | Poor NUTS mixing | Marginalise states via forward algorithm |
| `pm.HiddenMarkovChain` in RS-VAR | Not in standard PyMC 5 | Manual forward algorithm / NumPyro scan |
| `np.quantile(..., interpolation='higher')` | Deprecated | `method='higher'` |
| Particle filter with Python loop and `rng.choice` per particle | Very slow | Vectorised cumulative-probability sampling, systematic resampling |
| BOCPD uses `norm.pdf` with a t-scale | Approximate predictive | Proper Student-t predictive (`scipy.stats.t`) |
| MC Dropout/ensemble uncertainty via std | Not a proper decomposition | Mutual information (epistemic) + expected entropy (aleatoric) |
| `label_regimes` simple sort | Fragile mapping | Multi-feature signature + episode sanity test + Hungarian matching across refits |
| Deflated Sharpe sample | Simplified | Implement Bailey and Lopez de Prado (2014) fully, using expected-max Sharpe from n_trials and the variance of trial Sharpes |
| `flow_divergence` expression | Convoluted | Define as `(DII>0) & (FII<0)` boolean (and a continuous version) |
| Stacking on in-sample probs | Leakage | OOF only, time-respecting |
| ACI sample | Needs per-step set construction | Update alpha_t with the realised miscoverage and recompute sets online |

---

## 5. The Short List of Things Only the Human Can Do

Keep this list in `BLOCKERS.md`, prefilled, so the human can do it all in one sitting at the end. Everything else you do yourself.

| # | Task | When | Human steps (max) |
|---|---|---|---|
| H1 | Provide GitHub access to push to the private repo (if not already configured) | Start | Run `gh auth login` or add a PAT to `.env` |
| H2 | (Optional) Provide FII/DII or breadth CSVs if public scraping fails | Any time | Drop files in `data/raw/manual/` |
| H3 | (Optional) GPU run for foundation embeddings if no local GPU | After S7 notebook is ready | Open `scripts/colab_embed.ipynb` in Colab/Kaggle, Run All, download `emb_*.npy` into `data/interim/` |
| H4 | Provide the official Zetheta template, if available | Before S15 | Drop in `reports/template/` |
| H5 | Record the 10-minute demo video | After S15 | Follow `reports/demo_script.md`; run `python scripts/run_demo.py` and screen-record |
| H6 | Upload deliverables to the shared drive; grant read access to the Zetheta assessment team | Final | Upload `submission/` folder (built by `make submission`) |
| H7 | Transfer repo ownership to **@ZethetaIntern** | Final, after freeze | GitHub -> Settings -> Transfer ownership |
| H8 | Final sanity read of the executive summary and sign-off | Final | 15 minutes |

`make submission` must assemble `submission/` containing: report (PDF + editable), slides (PPTX + PDF), model card, validation pack, R codebase zip, backtest outputs, demo script, and a `CHECKLIST.md` with every item ticked or flagged.

---

## 6. Failure Handling and Retry Budgets

| Situation | Retry budget | Then |
|---|---|---|
| Package install conflict | 3 attempts (including split env) | Use the fallback in 2.1 and log it |
| MCMC divergences / poor R-hat | 4 attempts: (1) non-centred parameterisation, (2) tighter priors, (3) raise `target_accept` to 0.99, (4) reduce K/d or switch PyMC -> NumPyro | Mark `DIAGNOSTICS_FAILED`, exclude from ensemble, document |
| Model underperforms persistence | 2 attempts to improve features/regularisation | Keep it only if it adds diversity in stacking; otherwise exclude and document |
| Data source fails | Try 2 alternative sources/tickers | Proxy + flag, or synthetic (labelled) |
| Ensemble does not beat best member | Diagnostic checklist (S8) + 2 diversity attempts | Report honestly with diagnosis |
| BOCPD misses a break | Re-tune hazard, add multi-dim input | Report the miss and lag honestly |
| Compute too slow | Reduce stride/windows/draws; run overnight scripts | Document reduced settings |
| Test fails | Fix root cause; never delete or weaken a test without recording why in DECISIONS.md | |

Never silently skip a required component. If a component is truly impossible, produce the closest honest version and state the gap in the report, model card and PROGRESS.md.

---

## 7. Progress Tracking Templates

### PROGRESS.md
```
# PROGRESS
Last updated: <date>
## Stage status
| Stage | Status (RED/AMBER/GREEN) | Notes |
S0 Setup | | 
S1 Data | |
...
## In progress
## Next actions (ordered)
## Known issues
## Metrics snapshot (latest real numbers, with MLflow run ids)
```

### DECISIONS.md entry format
```
## D-<n>: <title>  (<date>)
Context: ...
Decision: ...
Alternatives considered: ...
Consequences / risks: ...
```

### BLOCKERS.md entry format
```
## B-<n>: <title>  [priority: low/med/high]  [blocking: nothing | stage X partially]
What is needed: ...
Exact steps for the human (<=5): ...
Workaround in use: ...
```

---

## 8. Execution Order and Gates (follow this order)

```
S0 -> S1 -> S2 -> S3 (evaluation + labels FIRST) -> S4 -> thin end-to-end skeleton (Gate G2)
   -> S5, S6 (parallel-able) -> S7 -> S8 -> S9 -> S10 -> S11 -> S12/S13 (continuous) -> S14 -> S15
```
- **Gate G2 (thin end-to-end):** `scripts/run_all.py --quick` runs data -> features -> HMM -> split-conformal -> naive overlay -> one IC artefact on a reduced dataset, in under 15 minutes. Build this **before** investing in the heavy models.
- Do not start S11 final backtest until S8 and S10 are green.
- Do not begin the final report polish until S11 holdout is evaluated and `freeze-v1` is tagged.
- Stretch items (sticky HDP-HMM, HSMM, hierarchical pooling, extra conformal variants, a Regime Lab prototype) only after all gates are green.

### Definition of Done (project)
- [ ] All six deliverables exist and build with `make submission`
- [ ] Every required model implemented, diagnosed, logged and in the model card
- [ ] Ensemble vs members comparison reported honestly with significance tests
- [ ] Conformal coverage (base, split, APS, ACI, Mondrian) documented, including per-regime and under shift
- [ ] BOCPD validated on 2018/2020 with FP rate on 2019
- [ ] Backtest with costs, IR, TE, DSR, PBO, conviction split, crisis attribution; holdout used once
- [ ] Python vs R cross-check within tolerance (or explained)
- [ ] `reproduce_call.py` passes for 3 dates
- [ ] No placeholder text, no fabricated numbers, all figures regenerate from code
- [ ] `BLOCKERS.md` lists only genuinely human-only items

---

## 9. First-Session Kickoff Prompt (paste this to your agent)

```
You are the autonomous engineer for this repo. Read AGENT_GUIDE.md fully, then:
1. Create the repo structure, environment, Makefile, MLflow utilities, PROGRESS.md,
   DECISIONS.md, and BLOCKERS.md (pre-fill the human-only table from section 5).
2. Complete Stage S1 (data), S2 (features), S3 (evaluation + labels) and S4 (classical models),
   following the specs, tests and fallbacks exactly.
3. Build the thin end-to-end skeleton (Gate G2).
Work through stages in order without waiting for me. Decide yourself on everything except
the human-only items, which you log in BLOCKERS.md and work around. Commit after each passing
sub-task. Never fabricate results. At the end of the session update PROGRESS.md with the real
status and metrics, and list the next three actions.
```

**Subsequent sessions:** "Read AGENT_GUIDE.md, PROGRESS.md, DECISIONS.md and BLOCKERS.md, run `make status`, and continue with the first red stage. Same rules."
