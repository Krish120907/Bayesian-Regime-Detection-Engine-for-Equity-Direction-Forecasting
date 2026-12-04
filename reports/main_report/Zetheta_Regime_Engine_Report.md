# Zetheta Indian Equity Bayesian Regime Detection Engine — Technical Report
**CIN: U62012MH2023PTC410415  |  Strictly Private and Confidential**

## 1. Executive Summary & Direction-Over-Price Thesis

Mission: Deliver calibrated, explainable probabilities over 5 ordinal Indian equity regimes (0=Risk-Off, 1=Post-Shock, 2=Transitional, 3=Late-Cycle, 4=Risk-On), wrapped in conformal prediction (Split, APS, Mondrian, ACI) to drive a cost-aware dynamic allocation overlay.
All metrics and tables below come strictly from executed pipeline runs on real NSE/FRED/Yahoo data.

---

## 2. Point-in-Time Data & Quality Audit

# Data Quality Summary

- Total NSE sessions: **4714** (2007-09-17 to 2026-12-04)
- Duplicate index dates: **0**
- Max calendar gap between NSE sessions: **6 days**
- Coverage check window: **2008-01-01 onward**

## Required Columns Coverage (Target >= 95%)

| column | coverage_2008_pct | missing_pct_all | outlier_count_15pct | first_valid |
| --- | --- | --- | --- | --- |
| nifty50_close | 100.0 | 0.0 | 1 | 2007-09-17 |
| india_vix_close | 98.643 | 2.864 | 120 | 2008-03-03 |
| usdinr_close | 99.72 | 0.276 | 0 | 2007-09-17 |
| gilt10y_yield | 100.0 | 0.106 | 0 | 2007-09-24 |

## Proxy & Splicing Notes
- `gilt10y_yield`: uses OECD `INDIRLTLT01STM` (2011-12+) and causal `IRSTCI01INM156N + 0.85%` splice for 2008-2011 (`gilt10y_is_spliced=1.0`). Raw un-spliced column preserved as `gilt10y_yield_raw`.
- `fii_flow_proxy` / `dii_flow_proxy`: causal market-observable proxies (`flow_proxy=1.0`) when full daily FII/DII history CSV is absent.
- Breadth & smallcap proxies: documented surrogates from 8 NSE sector indices + Midcap 50 / Next 50 (`breadth_proxy=1.0`, `smallcap_proxy=1.0`).


---

## 3. Causal Feature Registry (60 Features)

| name | group | description | economic_rationale | regime_informed | release_lag | version |
| --- | --- | --- | --- | --- | --- | --- |
| breadth_pct_pos_1d | breadth | Share of available NSE sector/cap indices with positive 1-day return | Broad participation vs narrow defensive leadership. | Risk-On vs Late-Cycle | 0 | 1.0.0 |
| breadth_pct_above_20dma | breadth | Share of available NSE sector/cap indices trading above their 20-day SMA | Detects internal market deterioration ahead of headline Nifty breakdown. | Late-Cycle / Transitional | 0 | 1.0.0 |
| breadth_pct_above_50dma | breadth | Share of available NSE sector/cap indices trading above their 50-day SMA | Medium-term breadth confirmation separating broad rallies from narrow bubbles. | Risk-On vs Late-Cycle | 0 | 1.0.0 |
| sector_disp_21d | breadth | Cross-sectional std of 21-day returns across NSE sector/cap indices | High dispersion marks rotation/late-cycle; correlation spikes collapse dispersion or spike stress. | Transitional / Late-Cycle | 0 | 1.0.0 |
| mid_large_spread_5d | capseg | 5-day log return spread: Nifty Midcap 50 minus Nifty 50 | Fast risk-appetite shift across domestic mid-cap vs flagship large-cap. | Post-Shock / Risk-On vs Risk-Off | 0 | 1.0.0 |
| mid_large_spread_21d | capseg | 21-day log return spread: Nifty Midcap 50 minus Nifty 50 | Measures domestic liquidity breadth vs large-cap flight-to-safety. | Late-Cycle / Risk-Off | 0 | 1.0.0 |
| mid_large_spread_63d | capseg | 63-day log return spread: Nifty Midcap 50 minus Nifty 50 | Quarterly cap-tier leadership rotation. | Risk-On vs Late-Cycle | 0 | 1.0.0 |
| next50_large_spread_21d | capseg | 21-day log return spread: Nifty Next 50 minus Nifty 50 | High-beta large-cap tier relative momentum. | Post-Shock / Risk-On | 0 | 1.0.0 |
| cap_momentum_z_63d | capseg | 63-day causal z-score of 21-day mid-vs-large spread | Detects frothy midcap outperformance (late-cycle) vs violent deleveraging. | Late-Cycle / Risk-Off | 0 | 1.0.0 |
| fii_5d_sum | flow | 5-day cumulative FII flow (or causal proxy) | Short-term foreign institutional liquidity impulse. | Risk-Off vs Risk-On | 0 | 1.0.0 |
| fii_21d_sum | flow | 21-day cumulative FII flow (or causal proxy) | Monthly foreign institutional positioning wave. | Risk-Off / Transitional / Risk-On | 0 | 1.0.0 |
| dii_5d_sum | flow | 5-day cumulative DII flow (or causal proxy) | Domestic institutional dip-buying / SIP absorption during foreign outflows. | Post-Shock / Transitional | 0 | 1.0.0 |
| flow_balance_21d | flow | 21-day net institutional flow balance (FII + DII) | Aggregate institutional net demand vs supply. | Risk-On vs Risk-Off | 0 | 1.0.0 |
| flow_divergence_bool | flow | Indicator (DII_5d > 0) & (FII_5d < 0) | Marks Indian structural regime where DII/SIP inflows absorb FII selling. | Post-Shock / Transitional | 0 | 1.0.0 |
| flow_divergence_cont | flow | Continuous 21-day flow divergence (DII - FII) scaled by rolling std | Intensity of domestic vs foreign institutional tug-of-war. | Transitional / Late-Cycle | 0 | 1.0.0 |
| fpi_z_60d | flow | 60-day causal z-score of 5-day FII flow | Normalised foreign flow extreme detector. | Risk-Off / Post-Shock | 0 | 1.0.0 |
| absorption_ratio_21d | flow | Kritzman 21-day absorption ratio (PC1 variance share across sector returns) | High PC1 dominance indicates systemic coupling / fragility before crashes. | Risk-Off / Late-Cycle | 0 | 1.0.0 |
| us10y_chg_21d | global | 21-day change in US 10-year Treasury yield (lagged 1d) | Global discount-rate shock driving EM/Indian FII outflows. | Risk-Off / Late-Cycle | 1 | 1.0.0 |
| dxy_ret_21d | global | 21-day log return of US Dollar Index (DXY, lagged 1d) | Strong USD tightens global dollar liquidity and pressures EM equities. | Risk-Off vs Risk-On | 1 | 1.0.0 |
| gold_ret_21d | global | 21-day log return of Gold futures (lagged 1d) | Safe-haven demand during macro stress and geopolitical uncertainty. | Risk-Off / Transitional | 1 | 1.0.0 |
| nifty_us10y_corr_63d | global | 63-day rolling correlation between Nifty 50 daily return and US 10Y yield change | Sign flip from positive (growth-led) to negative (rate-shock) flags regime shift. | Transitional / Late-Cycle | 1 | 1.0.0 |
| graph_density | graph | Density of sector correlation graph (edges with rolling 60d corr > 0.35) | Measures systemic co-movement tightening across Indian equity sectors. | Risk-Off / Transitional | 0 | 1.0.0 |
| graph_mean_edge_weight | graph | Mean positive pairwise correlation across sector graph edges | Spikes in crisis regimes when diversification breaks down. | Risk-Off vs Risk-On | 0 | 1.0.0 |
| graph_spectral_radius | graph | Normalized largest eigenvalue of sector correlation adjacency graph | Dominant systemic coupling factor across NSE sectors. | Risk-Off / Late-Cycle | 0 | 1.0.0 |
| graph_algebraic_connectivity | graph | Fiedler eigenvalue of normalized sector graph Laplacian | Measures how tightly coupled the least-connected sector cluster is to the market. | Transitional / Risk-Off | 0 | 1.0.0 |
| gilt10y_level | macro | India 10-year Gilt yield level (PIT-lagged) | Long-end sovereign financing cost and inflation expectations. | Late-Cycle / Risk-Off | 5 | 1.0.0 |
| gilt10y_chg_21d | macro | 21-day change in India 10-year Gilt yield | Yield spikes tighten financial conditions and weigh on equity multiples. | Risk-Off / Late-Cycle | 5 | 1.0.0 |
| gilt10y_chg_63d | macro | 63-day change in India 10-year Gilt yield | Quarterly bond-market tightening or easing impulse. | Post-Shock / Late-Cycle | 5 | 1.0.0 |
| usdinr_ret_5d | macro | 5-day log change in USD/INR | Rapid INR depreciation signals capital flight / external risk-off pressure. | Risk-Off | 0 | 1.0.0 |
| usdinr_ret_21d | macro | 21-day log change in USD/INR | Monthly FX trend impacting FII USD-denominated returns and imported inflation. | Risk-Off / Transitional | 0 | 1.0.0 |
| term_spread_proxy | macro | India 10Y Gilt yield minus policy/repo rate proxy | Yield curve slope reflecting monetary stance and growth expectations. | Post-Shock / Late-Cycle | 5 | 1.0.0 |
| real_rate_proxy | macro | Policy/repo rate minus PIT-lagged CPI YoY inflation | Real monetary tightness governing domestic liquidity and credit growth. | Late-Cycle / Risk-Off | 9 | 1.0.0 |
| brent_ret_21d | macro | 21-day log return of Brent crude oil | India is a net oil importer; crude surges pressure CAD, INR, and RBI stance. | Late-Cycle / Risk-Off | 0 | 1.0.0 |
| cpi_yoy_level | macro | India CPI YoY inflation (PIT-lagged) | Inflation regime governing RBI tightening risk. | Late-Cycle | 9 | 1.0.0 |
| ret_1d | returns | 1-day Nifty 50 log return | Captures immediate daily return shocks and directional pressure. | Risk-Off vs Risk-On | 0 | 1.0.0 |

---

## 4. Mathematical Theory & Architecture Summary

- Proper Scoring Rules: Ordinal RPS normalized by K-1, Log-Loss, Brier, ECE, Murphy decomposition.
- Marginalized Bayesian HMM & RS-VAR(1): Discrete states summed out via jax.lax.scan forward recursion.
- Uncertainty Decomposition: Epistemic (Mutual Information) = H(E[p]) - E[H(p)] (Aleatoric).
- Online Inference: Vectorized 6,000-particle PF (systematic resampling) + Student-t Normal-Gamma BOCPD.
- Conformal Prediction: Finite-sample Split LAC, APS, Mondrian, and shift-robust ACI (alpha_t update).

---

## 5. Classical HMM BIC & Dwell-Time Duration Tests

| n_states | log_likelihood | n_params | aic | bic | mean_stickiness |
| --- | --- | --- | --- | --- | --- |
| 3.0000 | -15568.8142 | 38.0000 | 31213.6284 | 31454.9986 | 0.9775 |
| 5.0000 | -11997.1012 | 74.0000 | 24142.2025 | 24612.2392 | 0.9607 |
| 7.0000 | -7040.2704 | 118.0000 | 14316.5408 | 15066.0587 | 0.9137 |

| state | n_spells | empirical_mean_days | markov_expected_days | ks_stat_geom | p_value_geom | geometric_rejected_5pct | nb_r | nb_p | delta_aic_geom_minus_nb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 21 | 18.8095 | 21.8155 | 0.1961 | 0.3481 | False | 0.9695 | 0.0516 | -1.2772 |
| 1 | 69 | 16.3768 | 20.4721 | 0.1772 | 0.0229 | True | 0.7579 | 0.0470 | 9.8446 |
| 2 | 20 | 23.7000 | 28.4578 | 0.1173 | 0.9165 | False | 1.3596 | 0.0565 | -2.3446 |
| 3 | 69 | 17.6087 | 22.3430 | 0.1043 | 0.4125 | False | 1.0993 | 0.0621 | 0.8982 |
| 4 | 29 | 35.3103 | 45.6049 | 0.1391 | 0.5809 | False | 0.9854 | 0.0279 | -0.1293 |

---

## 6. Bayesian Diagnostics & WAIC / PSIS-LOO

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


# Bayesian RS-VAR(1) Diagnostics & IRF Report

- Final Status: **DIAGNOSTICS_FAILED** (K=3, D=3: ['ret_1d', 'rvol_21d', 'breadth_pct_above_50dma'])
- R-hat max: `8.2500`
- ESS min: `4.0`
- Divergences: `72`
- Max |Risk-Off IRF - Risk-On IRF| on Nifty return: `0.0052` SD

## Staged Retry Log
- Attempt 1 (K=3, D=4): status=DIAGNOSTICS_FAILED, rhat_max=5.2600, ess_min=4.0, div=272
- Attempt 2 (K=3, D=3): status=DIAGNOSTICS_FAILED, rhat_max=8.2500, ess_min=4.0, div=72


| model | elpd_loo | se_loo | p_loo | elpd_waic | se_waic | p_waic | dse | loo_weight |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bayes_hmm | 4921.8065 | 37.7387 | 14.4759 | 4921.8574 | 37.7326 | 14.4250 | 0.0000 | 0.5000 |
| bayes_rsvar | 1073.5350 | 90.0527 | 1579.5539 | -350.5017 | 152.8902 | 3003.5906 | 0.0000 | 0.5000 |

---

## 7. BDL, Foundation Models & Sample Efficiency

| model | rps | logloss | brier | ece | rps_skill_persistence | mean_epistemic | mean_aleatoric | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mc_dropout | 0.1174 | 1.3106 | 0.6624 | 0.0941 | -4.2737 | 0.0600 | 1.1980 | UNDERPERFORMED_PERSISTENCE |
| variational_bnn | 0.1144 | 1.3743 | 0.6764 | 0.1521 | -4.1411 | 0.0417 | 0.9842 | UNDERPERFORMED_PERSISTENCE |
| deep_ensemble | 0.1108 | 1.2966 | 0.6568 | 0.0910 | -3.9796 | 0.0549 | 1.1587 | UNDERPERFORMED_PERSISTENCE |

| model | rps | logloss | brier | ece | rps_skill_persistence | mean_epistemic | mean_aleatoric |
| --- | --- | --- | --- | --- | --- | --- | --- |
| foundation_chronos | 0.1589 | 1.4858 | 0.7497 | 0.0622 | -6.1393 | 0.0866 | 1.2658 |
| foundation_second | 0.1534 | 1.4098 | 0.7220 | 0.0337 | -5.8947 | 0.0589 | 1.3565 |

| model | r2_rvol_21d | r2_ret_63d |
| --- | --- | --- |
| foundation_chronos | -0.8081 | 0.4165 |
| foundation_second | 0.1266 | 0.1776 |

---

## 8. Ensemble vs Members & Diebold-Mariano Tests

| model | rps | logloss | brier | ece | rps_skill_persistence | dm_vs_best_member_stat | dm_vs_best_member_pval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ensemble_final | 0.0007 | 0.0093 | 0.0042 | 0.0079 | 0.9687 | -8.9148 | 0.0000 |
| classical_hmm | 0.0027 | 0.0350 | 0.0157 | 0.0296 | 0.8859 | nan | nan |
| ensemble_stacking | 0.0027 | 0.0351 | 0.0157 | 0.0296 | 0.8858 | 3.3058 | 0.0009 |
| ensemble_bma | 0.0068 | 0.1573 | 0.0391 | 0.1401 | 0.7141 | 28.8524 | 0.0000 |
| bdl_deep_ensemble | 0.1089 | 1.3062 | 0.6642 | 0.0780 | -3.5528 | nan | nan |
| bdl_mc_dropout | 0.1138 | 1.3048 | 0.6647 | 0.0929 | -3.7574 | nan | nan |
| msreg | 0.1331 | 1.3334 | 0.6835 | 0.1863 | -4.5663 | nan | nan |
| bayes_hmm | 0.1344 | 1.3339 | 0.6873 | 0.1678 | -4.6213 | nan | nan |
| foundation_second | 0.1487 | 1.3999 | 0.7168 | 0.0198 | -5.2199 | nan | nan |
| foundation_chronos | 0.1562 | 1.4879 | 0.7537 | 0.0732 | -5.5322 | nan | nan |

---

## 9. Conformal Prediction & Calibration Evidence

| target_coverage | temp_scaled_used | temperature | base_coverage | base_set_size | split_coverage | split_set_size | aps_coverage | aps_set_size | mondrian_coverage | mondrian_set_size | aci_gamma | aci_coverage | aci_set_size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.9000 | False | 1.0011 | 1.0000 | 1.0178 | 1.0000 | 1.0110 | 1.0000 | 1.0560 | 0.9974 | 1.0042 | 0.0050 | 1.0000 | 1.0005 |

| regime | count | split_cov | aps_cov | mondrian_cov | aci_cov |
| --- | --- | --- | --- | --- | --- |
| Risk-Off | 48 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Post-Shock | 256 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Transitional | 505 | 1.0000 | 1.0000 | 0.9980 | 1.0000 |
| Late-Cycle | 392 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Risk-On | 709 | 1.0000 | 1.0000 | 0.9944 | 1.0000 |

---

## 10. Online Inference (BOCPD & Reconciliation)

| hazard | hazard_inv | alarm_threshold | ilfs_2018_lag_days | covid_lag_days | fp_2019_per_year | both_detected | selection_score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0050 | 200 | 0.3500 | 5.0000 | 4.0000 | 10.0000 | True | 14.0000 |
| 0.0067 | 150 | 0.3500 | 5.0000 | 4.0000 | 11.0000 | True | 14.5000 |
| 0.0029 | 350 | 0.2500 | 5.0000 | 4.0000 | 11.0000 | True | 14.5000 |
| 0.0100 | 100 | 0.4500 | 5.0000 | 4.0000 | 11.0000 | True | 14.5000 |
| 0.0200 | 50 | 0.4500 | 5.0000 | 4.0000 | 12.0000 | True | 15.0000 |
| 0.0100 | 100 | 0.3500 | 5.0000 | 4.0000 | 12.0000 | True | 15.0000 |
| 0.0067 | 150 | 0.2500 | 5.0000 | 4.0000 | 13.0000 | True | 15.5000 |
| 0.0050 | 200 | 0.2500 | 5.0000 | 4.0000 | 13.0000 | True | 15.5000 |
| 0.0200 | 50 | 0.3500 | 5.0000 | 4.0000 | 15.0000 | True | 16.5000 |
| 0.0100 | 100 | 0.2500 | 5.0000 | 4.0000 | 15.0000 | True | 16.5000 |

---

## 11. Historical Case Studies (2013-2024)

# Historical Market Episode Case Studies

All figures, drawdowns, P&L comparisons, and adaptation replays below are computed directly from stored market and out-of-fold model outputs.

## 2013 Taper Tantrum (`2013-08-28`)
- **BOCPD Peak Signal:** `2013-08-06` (P=0.466)
- **Buy & Hold Return / MaxDD:** `-1.06%` / `-13.70%`
- **Static 80/20 Return:** `-0.09%`
- **Base Regime Overlay Return / MaxDD:** `-1.99%` / `-11.98%`
- **Proposed Adaptation:** Add INR-depreciation momentum haircut (-15% conviction when usdinr_ret_21d > +3%)
- **Adapted Overlay Return / MaxDD:** `-1.61%` / `-11.74%`
- Chart: `reports/figures/cs_2013_taper_tantrum.png`

## 2016-17 Demonetisation (`2016-11-08`)
- **BOCPD Peak Signal:** `2016-09-30` (P=0.996)
- **Buy & Hold Return / MaxDD:** `2.63%` / `-11.66%`
- **Static 80/20 Return:** `2.75%`
- **Base Regime Overlay Return / MaxDD:** `2.92%` / `-9.70%`
- **Proposed Adaptation:** Event-day conviction haircut (-15%) + wider no-trade band (2.5%)
- **Adapted Overlay Return / MaxDD:** `3.07%` / `-9.62%`
- Chart: `reports/figures/cs_2016_demonetisation.png`

## 2018 IL&FS Liquidity Crisis (`2018-09-21`)
- **BOCPD Peak Signal:** `2018-12-17` (P=0.941)
- **Buy & Hold Return / MaxDD:** `1.76%` / `-14.55%`
- **Static 80/20 Return:** `2.07%`
- **Base Regime Overlay Return / MaxDD:** `1.77%` / `-11.70%`
- **Proposed Adaptation:** Activate Risk-Off hysteresis early when mid_large_spread_21d < -4%
- **Adapted Overlay Return / MaxDD:** `1.77%` / `-11.70%`
- Chart: `reports/figures/cs_2018_ilfs.png`

## 2020 COVID-19 Crash & Rebound (`2020-03-23`)
- **BOCPD Peak Signal:** `2020-05-07` (P=1.000)
- **Buy & Hold Return / MaxDD:** `-16.13%` / `-38.44%`
- **Static 80/20 Return:** `-12.02%`
- **Base Regime Overlay Return / MaxDD:** `-11.96%` / `-29.88%`
- **Proposed Adaptation:** Double defensive tilt (-15% max_tilt) when BOCPD P(recent_cp) > 0.35
- **Adapted Overlay Return / MaxDD:** `-12.04%` / `-29.02%`
- Chart: `reports/figures/cs_2020_covid.png`

## 2024 General Election Volatility (`2024-06-04`)
- **BOCPD Peak Signal:** `2024-08-05` (P=0.999)
- **Buy & Hold Return / MaxDD:** `12.48%` / `-5.93%`
- **Static 80/20 Return:** `10.59%`
- **Base Regime Overlay Return / MaxDD:** `9.81%` / `-5.20%`
- **Proposed Adaptation:** Pre-event 25% conviction haircut on scheduled election result window
- **Adapted Overlay Return / MaxDD:** `9.97%` / `-5.11%`
- Chart: `reports/figures/cs_2024_election.png`


---

## 12. Backtest, Overfitting (DSR/PBO), Governance & R Cross-Check

| ann_return | ann_vol | sharpe | bh_ann_return | bh_sharpe | information_ratio | tracking_error | max_drawdown | bh_max_drawdown | ann_turnover | total_cost_drag | hit_rate | low_conv_sharpe | dsr | n_trials_logged | pbo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1287 | 0.1439 | 0.8940 | 0.1497 | 0.8152 | -0.4855 | 0.0433 | -0.2988 | -0.3844 | 1.4044 | 0.0165 | 0.5541 | 0.8940 | 0.9812 | 125.0000 | 0.7220 |

| window | strat_cum_ret | bh_cum_ret | strat_max_dd | bh_max_dd |
| --- | --- | --- | --- | --- |
| 2020_covid_feb_jun | -0.0990 | -0.1388 | -0.2909 | -0.3763 |
| 2024_election_jun | 0.0493 | 0.0657 | -0.0520 | -0.0593 |
| rest_of_sample | 1.1160 | 1.3717 | -0.1466 | -0.1723 |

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


---

*CIN: U62012MH2023PTC410415  |  Strictly Private and Confidential*