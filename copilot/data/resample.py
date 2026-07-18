"""Local OHLC resampling — the call-saving layer.

Fetch only the lowest timeframe from Tiingo and derive higher timeframes
locally (M5 → M15/H1/H4), instead of a separate API call per timeframe. This
cuts request volume ~3x and keeps us inside the free tier.

No lookahead: any target-timeframe bucket that isn't fully covered by source
candles (notably the trailing, still-forming bucket) is dropped.
"""

from __future__ import annotations

import pandas as pd

from copilot.data.tiingo_client import OHLC_COLUMNS, timeframe_minutes

# Internal timeframe code -> pandas resample frequency alias.
_PANDAS_FREQ: dict[str, str] = {
    "M1": "1min",
    "M5": "5min",
    "M15": "15min",
    "M30": "30min",
    "H1": "1h",
    "H4": "4h",
    "D": "1D",
    "D1": "1D",
}


def _pandas_freq(timeframe: str) -> str:
    """Return the pandas resample alias for a timeframe code."""
    freq = _PANDAS_FREQ.get(timeframe.upper())
    if freq is None:
        supported = ", ".join(sorted(_PANDAS_FREQ))
        raise ValueError(
            f"Unsupported timeframe {timeframe!r}. Supported: {supported}"
        )
    return freq


def _infer_source_minutes(times: pd.Series) -> int:
    """Infer the source candle size (minutes) from the smallest time gap."""
    diffs = times.sort_values().diff().dropna()
    if diffs.empty:
        raise ValueError("Need at least two candles to infer source timeframe.")
    seconds = diffs.dt.total_seconds().min()
    minutes = int(round(seconds / 60.0))
    if minutes <= 0:
        raise ValueError("Could not infer a positive source timeframe.")
    return minutes


def resample_ohlc(df: pd.DataFrame, target_timeframe: str) -> pd.DataFrame:
    """Aggregate a lower-timeframe OHLC frame into ``target_timeframe``.

    Aggregation per bucket: ``open`` = first, ``high`` = max, ``low`` = min,
    ``close`` = last, ``tick_volume`` = sum (NA-preserving — all-NA in, NA out;
    volume is never fabricated).

    Only **complete** buckets are returned: a bucket is kept only if it
    contains the full number of source candles it should
    (``target_minutes / source_minutes``). This drops the trailing partial
    bucket and any session-shortened edge, so no lookahead reaches callers.

    Args:
        df: Source OHLC frame (the M1 contract columns), oldest first.
        target_timeframe: Higher timeframe code, e.g. ``"M15"`` or ``"H4"``.

    Returns:
        A new OHLC frame at ``target_timeframe`` with the same column contract,
        oldest first.

    Raises:
        ValueError: If required columns are missing or the target timeframe is
            not coarser than the source.
    """
    missing = [c for c in OHLC_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"resample_ohlc requires columns {missing}")

    result_cols = OHLC_COLUMNS
    if df.empty:
        return df.copy()

    target_minutes = timeframe_minutes(target_timeframe)
    source_minutes = _infer_source_minutes(df["time"])
    if target_minutes < source_minutes:
        raise ValueError(
            f"Target timeframe ({target_minutes}m) is finer than the source "
            f"({source_minutes}m); resampling only aggregates upward."
        )
    if target_minutes % source_minutes != 0:
        raise ValueError(
            f"Target ({target_minutes}m) is not a whole multiple of the source "
            f"({source_minutes}m)."
        )
    expected_per_bucket = target_minutes // source_minutes

    freq = _pandas_freq(target_timeframe)
    work = df.set_index("time").sort_index()
    grouped = work.resample(freq, label="left", closed="left")

    aggregated = grouped.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        tick_volume=("tick_volume", lambda s: s.sum(min_count=1)),
    )
    counts = grouped["open"].count()

    # Keep only fully-covered buckets (drops trailing/edge partials).
    complete = counts >= expected_per_bucket
    aggregated = aggregated[complete].dropna(subset=["open"])

    aggregated = aggregated.reset_index().rename(columns={"index": "time"})
    # Preserve the nullable volume dtype through the round-trip.
    aggregated["tick_volume"] = aggregated["tick_volume"].astype("Int64")
    return aggregated[result_cols].reset_index(drop=True)
