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
