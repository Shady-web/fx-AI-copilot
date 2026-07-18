"""Candle-close detection and helpers (poll-based, no WebSockets).

The core comparison is a pure function so it can be unit-tested with synthetic
timestamps and no network. A thin Tiingo-backed wrapper is provided for the
monitor loop.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from copilot.data import tiingo_client


def detect_new_close(
    latest_closed_time: datetime,
    last_seen_time: datetime | None,
) -> tuple[bool, datetime]:
    """Pure comparison: has a new candle closed since ``last_seen_time``?

    Args:
        latest_closed_time: Timestamp of the most recent *closed* candle.
        last_seen_time: Timestamp of the last candle the caller processed, or
            ``None`` if nothing has been seen yet.

    Returns:
        ``(is_new, latest_closed_time)``. ``is_new`` is ``True`` when this is
        the first observation (``last_seen_time is None``) or when
        ``latest_closed_time`` is strictly newer than ``last_seen_time``. The
        returned timestamp is the value the caller should store as the new
        ``last_seen_time``.
    """
    if last_seen_time is None:
        return True, latest_closed_time
    return latest_closed_time > last_seen_time, latest_closed_time


def get_last_closed_candle_time(symbol: str, timeframe: str) -> datetime:
    """Fetch the timestamp of the most recent closed candle from Tiingo.

    Args:
        symbol: Symbol in any common form, e.g. ``\"EURUSD\"``.
        timeframe: Timeframe code, e.g. ``\"M5\"``.

    Returns:
        A timezone-aware UTC datetime for the latest closed candle.
    """
    frame = tiingo_client.get_ohlc(symbol, timeframe, 1)
    return frame["time"].iloc[-1].to_pydatetime()


def is_new_candle_closed(
    symbol: str,
    timeframe: str,
    last_seen_time: datetime | None,
    latest_closed_time: datetime | None = None,
) -> tuple[bool, datetime]:
    """Detect whether a new candle has closed for ``symbol``/``timeframe``.

    Pure and testable: pass ``latest_closed_time`` to compare against
    synthetic data without any network call. When it is omitted, the latest
    closed candle time is fetched from Tiingo.

    Args:
        symbol: Symbol in any common form.
        timeframe: Timeframe code.
        last_seen_time: Last processed candle time, or ``None`` if none yet.
        latest_closed_time: Optional injected latest closed candle time. When
            provided, no network call is made (used by tests and by callers
            that already have the value).

    Returns:
        ``(is_new, new_time)`` — see :func:`detect_new_close`.
    """
    if latest_closed_time is None:
        latest_closed_time = get_last_closed_candle_time(symbol, timeframe)
    return detect_new_close(latest_closed_time, last_seen_time)


def last_closed_candles(symbol: str, timeframe: str, count: int) -> pd.DataFrame:
    """Return the last ``count`` closed candles as a DataFrame.

    Thin wrapper over :func:`copilot.data.tiingo_client.get_ohlc` for the
    monitor loop and backtests.

    Args:
        symbol: Symbol in any common form.
        timeframe: Timeframe code.
        count: Number of closed candles to return.

    Returns:
        DataFrame with columns ``[time, open, high, low, close, tick_volume]``,
        ordered oldest first.
    """
    return tiingo_client.get_ohlc(symbol, timeframe, count)
