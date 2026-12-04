"""Indian equity transaction cost model (STT, stamp duty, brokerage, and impact)."""

from __future__ import annotations

import numpy as np


def compute_transaction_cost(
    turnover: np.ndarray | float,
    large_cap_one_way_bps: float = 15.0,
    slippage_bps: float = 5.0,
    midcap_share: float = 0.0,
    midcap_impact_bps: float = 40.0,
) -> np.ndarray | float:
    """Compute realistic Indian equity one-way transaction costs (in decimal return units).

    Assumptions:
    - Large-cap NIFTY 50 / liquid ETF sleeve: ~15 bps one-way (incl. STT ~10 bps delivery
      amortized / futures roll, stamp duty, SEBI/exchange charges, brokerage) + 5 bps slippage.
    - Optional mid/small-cap sleeve adds ~40 bps market impact scaled by ``midcap_share``.
    """
    eff_bps = (
        (1.0 - midcap_share) * large_cap_one_way_bps
        + midcap_share * (large_cap_one_way_bps + midcap_impact_bps)
        + slippage_bps
    )
    return np.asarray(turnover, dtype=float) * (eff_bps * 1e-4)
