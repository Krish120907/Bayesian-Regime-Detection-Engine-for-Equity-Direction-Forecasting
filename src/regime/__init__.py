"""Bayesian Regime Detection Engine for Indian Equity Direction Forecasting."""

__version__ = "0.1.0"

REGIME_NAMES: tuple[str, ...] = (
    "Risk-Off",
    "Post-Shock",
    "Transitional",
    "Late-Cycle",
    "Risk-On",
)
N_REGIMES: int = 5
