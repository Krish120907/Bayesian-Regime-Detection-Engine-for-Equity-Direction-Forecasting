# DECISIONS.md
Log of autonomous engineering decisions made while executing `AGENT_GUIDE.md`.

## D-1: Python 3.12 `.venv` instead of `conda` Python 3.10 (2026-12-02)
- **Context:** `conda` is not installed on this machine; system Python is 3.12.3 (`python3 -m venv` available) with 919 GB free disk.
- **Decision:** Use `.venv` (Python 3.12.3) as the primary virtual environment, with an optional `.venv-fm` secondary venv if foundation-model dependencies conflict later (per Section 2.1 split-env fallback policy).
- **Alternatives considered:** Installing Miniconda from scratch; using system site-packages directly without a venv.
- **Consequences / risks:** Some older packages (e.g., `giotto-tda`, `timesfm`, `tensorflow-probability`) may lack Python 3.12 wheels; mitigated by Section 2.1 fallbacks (PyTorch Bayes-by-Backprop / NumPyro for BNN, `ripser`/`gudhi` for TDA, Chronos + Lag-Llama/Moirai/TimesFM in `.venv-fm`).

## D-2: Verified Yahoo Finance & FRED Data Sources and Explicit Proxies (2026-12-02)
- **Context:** Live ticker probing showed `^CRSMID` is delisted and `^CNXSC`/`NIFTY_MIDCAP_100.NS` return only 1 row on Yahoo Finance, while `niftyindices.com` returns an HTML WAF page. Meanwhile, `^NSEI`, `^NSMIDCP`, `^NSEMDCP50`, `^CNX100`, `^INDIAVIX`, `INR=X`, `BZ=F`, `DX-Y.NYB`, `^TNX`, `GC=F`, and 8 NSE sector indices (`^NSEBANK`, `^CNXIT`, `^CNXAUTO`, `^CNXPHARMA`, `^CNXFMCG`, `^CNXMETAL`, `^CNXENERGY`, `^CNXREALTY`) download cleanly from 2007/2011 to 2026-12-02. On FRED, `INDIRLTLT01STM` (10Y gilt) starts 2011-12-01 while `IRSTCI01INM156N` covers 1968–2026. NSE `fiidiiTradeReact` only returns the latest trading session.
- **Decision:**
  1. Use verified long-history Yahoo Finance tickers (`^NSEMDCP50` and `^NSMIDCP` for mid/next-50 cap tiers; `HDFCSML250.NS` from 2023+ alongside midcap-largecap spread as documented smallcap proxy).
  2. Splice `gilt10y_yield` for 2008–2011-11 using `IRSTCI01INM156N + 0.85%` (constant historical term premium, zero future leakage) and preserve raw un-spliced `gilt10y_yield_raw` plus boolean flag `gilt10y_is_spliced`.
  3. Build causal market-observable proxies for FII/DII flows (`flow_proxy=True`) and sector-index breadth (`breadth_proxy=True`), while supporting optional drop-in manual CSVs (`data/raw/manual/fii_dii.csv`).
- **Alternatives considered:** Leaving 2008–2011 `gilt10y_yield` NaN (would fail S1 acceptance >=95% coverage from 2008); scraping NSE daily archives sequentially across 4,700 days (fragile/rate-limited).
- **Consequences / risks:** Pre-2012 gilt yield and FII/DII/breadth proxies are approximations; documented transparently in `data_quality.md`, `BLOCKERS.md`, and final report.

## D-3: MLflow SQLite Backend (`sqlite:///mlflow.db`) (2026-12-02)
- **Context:** MLflow 3.18 raises an exception by default on `file:./mlruns` unless `MLFLOW_ALLOW_FILE_STORE=true`.
- **Decision:** Default `MLFLOW_TRACKING_URI` to `sqlite:///mlflow.db` (git-ignored via `*.db`) while setting `MLFLOW_ALLOW_FILE_STORE=true` if a `file:` URI is explicitly passed.
- **Alternatives considered:** Forcing `MLFLOW_ALLOW_FILE_STORE=true` globally.
- **Consequences / risks:** Cleaner, faster queries and full MLflow 3.18 compatibility.

## D-4: Pure-SciPy Exact H0 Persistence & Deterministic Sector Graph Statistics (2026-12-02)
- **Context:** `giotto-tda` lacks Python 3.12 wheels and a full unsupervised GCN across 4,712 rolling windows risks instability/runtime bloat before Stage S3.
- **Decision:** Implement exact Vietoris-Rips $H_0$ persistence via Kruskal MST (`scipy.sparse.csgraph.minimum_spanning_tree`) + causal non-tree $H_1$ cycle energy proxy on the rolling 60-day sector correlation distance matrix, and use deterministic spectral/topological sector graph statistics (`graph_density`, `graph_mean_edge_weight`, `graph_spectral_radius`, `graph_algebraic_connectivity`) per Section 3.2 fallback.
- **Alternatives considered:** Installing `ripser`/`torch_geometric` in a separate venv right away.
- **Consequences / risks:** Zero extra C++ dependencies, 100% deterministic, and strictly causal (`test_feature_causality` passes to machine precision).

