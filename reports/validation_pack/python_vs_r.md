# Python vs R Cross-Validation Pack

- Rscript available: **False** (executed=False)
- Status note: Rscript binary not installed in environment; see BLOCKERS.md (B-3).

## Target Verification Tolerances (AGENT_GUIDE Section 3.13)
| Check | Tolerance | Python Reference | R Counterpart | Status |
| --- | --- | --- | --- | --- |
| HMM filtered probs (Hungarian aligned) | MAE < 0.05 | `data/interim/crosscheck_inputs.csv` | `r/hmm.R` (`depmixS4`) | PENDING_R_ENV |
| Transition matrix max abs diff | < 0.05 | `hmm.py` | `r/hmm.R` | PENDING_R_ENV |
| Split-conformal & ECE | abs diff < 0.01 | cov=1.0000, ece=0.0298 | `r/conformal.R` | PENDING_R_ENV |
| 3-state Markov Switching | aligned | `msreg.py` | `r/msw.R` (`MSwM`) | PENDING_R_ENV |
| Bayesian marginalized HMM | Stan | `bayes_hmm.py` | `r/bayes.R` (`r/bayes_hmm.stan`) | PENDING_R_ENV |
| Changepoints | aligned | `bocpd.py` | `r/changepoint.R` | PENDING_R_ENV |
