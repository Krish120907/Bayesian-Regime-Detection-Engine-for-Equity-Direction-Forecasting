"""Regime-driven dynamic equity allocation overlay with Kelly, hysteresis, and no-trade band."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from regime.utils.config import load_config


def load_event_haircuts(dates: pd.DatetimeIndex) -> np.ndarray:
    """Map scheduled Indian macro/political event dates (+/- 2 trading days) to conviction haircuts."""
    cfg = load_config("events")
    haircuts = np.zeros(len(dates), dtype=float)
    for ev in cfg.get("events", []):
        ev_dt = pd.Timestamp(ev["date"])
        hc = float(ev.get("conviction_haircut", 0.0))
        mask = (dates >= ev_dt - pd.Timedelta(days=3)) & (dates <= ev_dt + pd.Timedelta(days=2))
        haircuts[mask] = np.maximum(haircuts[mask], hc)
    return haircuts


def compute_overlay_weights(
    probs: np.ndarray,
    convictions: np.ndarray,
    dates: pd.DatetimeIndex,
    base_weight: float = 0.80,
    max_tilt: float = 0.10,
    fractional_kelly: float = 0.25,
    hysteresis_enter: float = 0.60,
    hysteresis_exit: float = 0.40,
    no_trade_band: float = 0.015,
    regime_mu_annual: np.ndarray | None = None,
    regime_vol_annual: np.ndarray | None = None,
) -> dict[str, Any]:
    """Convert daily regime probabilities + conformal convictions into long-only equity weights.

    Pipeline per day:
    1. Mixture return/variance moments -> raw Kelly signal.
    2. Event-adjusted conviction = conviction * (1 - event_haircut).
    3. Hysteresis state machine on risk-off / risk-on tilt activation.
    4. Clip tilt to ``[-max_tilt, +max_tilt]``, apply no-trade band ``1.5%``, long-only ``[0, 1]``.
    """
    p = np.asarray(probs, dtype=float)
    conv = np.asarray(convictions, dtype=float)
    n = len(p)

    # Default economic annualized return & vol priors per ordinal regime (Risk-Off .. Risk-On)
    mu_r = regime_mu_annual if regime_mu_annual is not None else np.array([-0.25, 0.05, 0.08, 0.12, 0.22])
    sig_r = regime_vol_annual if regime_vol_annual is not None else np.array([0.32, 0.24, 0.16, 0.14, 0.11])

    haircuts = load_event_haircuts(dates)
    eff_conv = np.clip(conv * (1.0 - haircuts), 0.0, 1.0)

    weights = np.zeros(n, dtype=float)
    raw_targets = np.zeros(n, dtype=float)
    cur_w = float(base_weight)
    active_tilt_sign = 0  # -1 defensive, 0 neutral, +1 aggressive

    for t in range(n):
        mix_mu = float(p[t] @ mu_r)
        mix_var = float(p[t] @ (sig_r ** 2 + mu_r ** 2) - mix_mu ** 2)
        kelly_excess = (mix_mu - 0.06) / max(mix_var, 0.01)
        # Center around typical neutral Kelly and scale by fractional Kelly
        tilt_signal = fractional_kelly * np.tanh(0.25 * (kelly_excess - 1.5))

        p_bull = float(p[t, 3] + p[t, 4])
        p_bear = float(p[t, 0] + 0.5 * p[t, 1])

        if active_tilt_sign == 0:
            if p_bull >= hysteresis_enter:
                active_tilt_sign = 1
            elif p_bear >= hysteresis_enter:
                active_tilt_sign = -1
        elif active_tilt_sign == 1 and p_bull < hysteresis_exit:
            active_tilt_sign = 0
        elif active_tilt_sign == -1 and p_bear < hysteresis_exit:
            active_tilt_sign = 0

        if active_tilt_sign == 0:
            tilt = 0.5 * tilt_signal * eff_conv[t]
        else:
            tilt = max_tilt * active_tilt_sign * eff_conv[t]

        tilt = float(np.clip(tilt, -max_tilt, max_tilt))
        target_w = float(np.clip(base_weight + tilt, 0.0, 1.0))
        raw_targets[t] = target_w

        if t == 0 or abs(target_w - cur_w) >= no_trade_band:
            cur_w = target_w
        weights[t] = cur_w

    return {
        "weights": weights,
        "raw_targets": raw_targets,
        "effective_conviction": eff_conv,
        "event_haircuts": haircuts,
    }
