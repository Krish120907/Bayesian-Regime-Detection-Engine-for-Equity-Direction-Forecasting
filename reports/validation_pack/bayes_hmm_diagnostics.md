# Bayesian HMM Diagnostics Report

- Final Status: **OK**
- Data range (Dev): `2008-03-03` to `2025-09-01` (4238 days)
- R-hat max: `1.0085` (threshold < 1.01)
- ESS bulk min: `1573.7` (threshold > 400)
- ESS tail min: `1024.2` (threshold > 400)
- Divergences: `0` (threshold == 0)

## Retry Log
- Attempt 1 (K=3, target_accept=0.95): status=OK, rhat_max=1.0085, ess_bulk_min=1573.7, ess_tail_min=1024.2, div=0

## Posterior Mean Emissions & Expected Durations

 state   mu_mean  sigma_mean  expected_duration_days
     0 -0.001884    0.037805                6.806314
     1 -0.000517    0.011635               13.725794
     2  0.001291    0.006154               24.275753
