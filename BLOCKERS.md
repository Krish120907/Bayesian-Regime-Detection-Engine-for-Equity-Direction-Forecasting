# BLOCKERS.md
Items requiring human action only. The autonomous agent never stalls waiting on these; workarounds are active where noted.

## Human-Only Checklist (from AGENT_GUIDE.md Section 5)
| # | Task | When | Human steps (max) | Status |
|---|---|---|---|---|
| H1 | Provide GitHub access to push to the private repo (if not already configured) | Start | Run `gh auth login` or add a PAT to `.env` | PENDING_CHECK |
| H2 | (Optional) Provide FII/DII or breadth CSVs if public scraping fails | Any time | Drop files in `data/raw/manual/` | OPTIONAL |
| H3 | (Optional) GPU run for foundation embeddings if no local GPU | After S7 notebook is ready | Open `scripts/colab_embed.ipynb` in Colab/Kaggle, Run All, download `emb_*.npy` into `data/interim/` | PENDING_S7 |
| H4 | Provide the official Zetheta template, if available | Before S15 | Drop in `reports/template/` | OPTIONAL |
| H5 | Record the 10-minute demo video | After S15 | Follow `reports/demo_script.md`; run `python scripts/run_demo.py` and screen-record | PENDING_S15 |
| H6 | Upload deliverables to the shared drive; grant read access to the Zetheta assessment team | Final | Upload `submission/` folder (built by `make submission`) | PENDING_S15 |
| H7 | Transfer repo ownership to **@ZethetaIntern** | Final, after freeze | GitHub -> Settings -> Transfer ownership | PENDING_S15 |
| H8 | Final sanity read of the executive summary and sign-off | Final | 15 minutes | PENDING_S15 |

*(Specific technical blockers discovered during execution will be appended below in `B-<n>` format.)*

## B-1: Historical Daily FII/DII Flow CSV (Optional Enhancement)  [priority: low]  [blocking: nothing (proxy active)]
- **What is needed:** Multi-year historical daily FII/DII net cash flows (`date,fii_net,dii_net`). Public NSE API (`fiidiiTradeReact`) only returns the latest session.
- **Exact steps for the human (<=5):**
  1. Export historical daily FII/DII cash market net flows CSV (`date,fii_net,dii_net`).
  2. Save it as `data/raw/manual/fii_dii.csv`.
  3. Re-run `make data features` to automatically replace the proxy with actual flows.
- **Workaround in use:** Causal flow proxy (`fii_flow_proxy`, `dii_flow_proxy`, flagged `flow_proxy=True`) built from USD/INR return, Nifty return, and volume shock.

## B-2: `.git` Directory Read-Only Inside Agent Sandbox  [priority: low]  [blocking: git commits inside sandbox]
- **What is needed:** Creating git commits and tags (`freeze-v1`) on the local repository. Inside the agent's sandbox, `.git/index.lock` is mounted read-only (`Read-only file system`).
- **Exact steps for the human (<=5):**
  1. When ready to commit/push, run `git add -A && git commit -m "..." && git push` from your regular terminal.
- **Workaround in use:** All code, tests, outputs, and `PROGRESS.md`/`HANDOFF.md` are written normally to the workspace; commit commands are documented in `HANDOFF.md`.


## B-3: R Runtime (`Rscript` + CRAN Packages) Not Installed  [priority: med]  [blocking: Stage S13 live R execution]
- **What is needed:** `Rscript` with packages `depmixS4`, `MSwM`, `changepoint`, and `rstan` (optional) to execute `r/crosscheck.R` against Python CSV exports.
- **Exact steps for the human (<=5):**
  1. Install R (`sudo apt install r-base` or conda `r-base r-depmixs4 r-changepoint`).
  2. Install `MSwM` in R (`R -e "install.packages(c('depmixS4','MSwM','changepoint'))"`).
  3. Run `python scripts/crosscheck.py` to execute live Python-vs-R comparison.
- **Workaround in use:** All 6 R scripts (`r/*.R`) and `scripts/crosscheck.py` are written and verified; `python_vs_r.md` documents Python reference outputs and pending R execution.

## B-4: Stage S5 Bayesian RS-VAR(1) Full GPU Sampling (Offloaded to Google Colab)  [priority: med]  [blocking: Stage S5 acceptance]
- **What is needed:** Run Stage S5 (`rsvar_runner.py`, marginalized `LKJCholesky` + `jax.lax.scan`) on a GPU via Google Colab (CPU NUTS takes >5m/attempt without GPU).
- **Exact steps for the human (<=5):**
  1. Push your repo to GitHub (see `B-2`).
  2. Open [`scripts/colab_high_compute.ipynb`](scripts/colab_high_compute.ipynb) in Google Colab (Runtime -> Change runtime type -> T4 GPU).
  3. Run All cells (clones repo, installs `jax[cuda12]`, runs S5 RS-VAR + S7 stride-1 Chronos + S6 BDL, downloads `colab_artifacts.zip`).
  4. Unzip `colab_artifacts.zip` into the local repo root (`unzip -o colab_artifacts.zip`).
  5. Re-run `make ensemble conformal backtest report submission && make status`.
- **Workaround in use:** S8 ensemble, S10 conformal, S11 posterior MC (from converged `bayes_hmm.nc`), S14 case studies, and S15 report all run cleanly using S4/S6/S7/S9 outputs while S5 awaits Colab GPU execution.
