# Data Quality Summary

- Total NSE sessions: **4712** (2007-09-17 to 2026-12-02)
- Duplicate index dates: **0**
- Max calendar gap between NSE sessions: **6 days**
- Coverage check window: **2008-01-01 onward**

## Required Columns Coverage (Target >= 95%)

| column | coverage_2008_pct | missing_pct_all | outlier_count_15pct | first_valid |
| --- | --- | --- | --- | --- |
| nifty50_close | 100.0 | 0.0 | 1 | 2007-09-17 |
| india_vix_close | 98.642 | 2.865 | 120 | 2008-03-03 |
| usdinr_close | 99.72 | 0.276 | 0 | 2007-09-17 |
| gilt10y_yield | 100.0 | 0.106 | 0 | 2007-09-24 |

## Proxy & Splicing Notes
- `gilt10y_yield`: uses OECD `INDIRLTLT01STM` (2011-12+) and causal `IRSTCI01INM156N + 0.85%` splice for 2008-2011 (`gilt10y_is_spliced=1.0`). Raw un-spliced column preserved as `gilt10y_yield_raw`.
- `fii_flow_proxy` / `dii_flow_proxy`: causal market-observable proxies (`flow_proxy=1.0`) when full daily FII/DII history CSV is absent.
- Breadth & smallcap proxies: documented surrogates from 8 NSE sector indices + Midcap 50 / Next 50 (`breadth_proxy=1.0`, `smallcap_proxy=1.0`).
