"""NSE trading calendar builder and causal alignment utilities."""

from __future__ import annotations

import pandas as pd

from regime.utils.logging import get_logger

logger = get_logger(__name__)


def build_nse_calendar(nifty_df: pd.DataFrame, start_date: str | None = None) -> pd.DatetimeIndex:
    """Build the NSE trading calendar directly from Nifty 50 traded sessions.

    Parameters
    ----------
    nifty_df : pd.DataFrame
        Nifty 50 OHLCV DataFrame indexed by trading date.
    start_date : str | None
        Optional lower bound date filter.

    Returns
    -------
    pd.DatetimeIndex
        Sorted, unique, tz-naive NSE trading session dates.
    """
    idx = pd.to_datetime(nifty_df.index).tz_localize(None).normalize()
    idx = idx.dropna().unique().sort_values()
    if "close" in nifty_df.columns:
        valid = nifty_df["close"].notna().values
        idx = pd.to_datetime(nifty_df.index[valid]).tz_localize(None).normalize().unique().sort_values()
    if start_date is not None:
        idx = idx[idx >= pd.Timestamp(start_date)]
    idx.name = "date"
    return idx


def align_to_calendar(
    df: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    ffill_columns: list[str] | None = None,
    ffill_limit: int | None = None,
) -> pd.DataFrame:
    """Reindex a DataFrame onto the NSE trading calendar without forward-filling returns/flows.

    Parameters
    ----------
    df : pd.DataFrame
        Source frame indexed by date.
    calendar : pd.DatetimeIndex
        Target NSE session index.
    ffill_columns : list[str] | None
        Explicit list of *level* columns (e.g. macro yields, FX levels on global holidays)
        permitted to forward-fill onto NSE dates. Columns not listed are never forward-filled.
    ffill_limit : int | None
        Maximum consecutive sessions to forward-fill (None for monthly macro levels after lag).
    """
    if df.empty:
        return pd.DataFrame(index=calendar, columns=df.columns, dtype=float)

    aligned = df.copy()
    aligned.index = pd.to_datetime(aligned.index).tz_localize(None).normalize()
    aligned = aligned[~aligned.index.duplicated(keep="last")].sort_index()

    # Combine index first for lower-frequency series (like month-end macro) so values land on
    # the next NSE trading session causally rather than vanishing between calendar days.
    union_idx = calendar.union(aligned.index).sort_values()
    expanded = aligned.reindex(union_idx)

    if ffill_columns:
        cols = [c for c in ffill_columns if c in expanded.columns]
        if cols:
            expanded[cols] = expanded[cols].ffill(limit=ffill_limit)

    out = expanded.reindex(calendar)
    out.index.name = "date"
    return out
