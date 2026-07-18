"""A fixed, hardcoded OHLC series for deterministic indicator validation.

Realistic FX-scale prices (EURUSD around 1.10). The data is fully determined by
literal constants in this file — no RNG, no network — so indicator outputs are
reproducible bit-for-bit. Close prices are built from a hardcoded list of
per-bar moves in pips; highs/lows use fixed spreads so True Range exercises the
previous-close gap. ``tick_volume`` is left NA to mirror the Tiingo FX feed.
"""

from __future__ import annotations

import pandas as pd

# Starting price and pip size.
_BASE = 1.10000
_PIP = 0.00010

# Hardcoded per-bar close moves in pips (index 0 is the starting bar, move 0).
# Chosen with sustained up/down runs and reversals so RSI spans its range and
# is not pinned at 0/100. 60 bars total. This IS the fixed test data.
_PIP_MOVES: list[int] = [
    0, 3, 5, -2, 4, 6, -1, -3, 2, 5,
    7, -4, -2, 3, 1, -5, -6, 2, 4, 8,
    3, -2, -4, -1, 5, 6, 2, -3, -7, -2,
    4, 5, 1, -2, 3, 6, 8, -1, -4, -3,
    2, 5, 7, 9, -2, -5, -6, -3, 1, 4,
    6, 2, -1, -4, 3, 5, 7, -2, -3, 1,
]

# Fixed spreads (in pips) applied to each close to form the bar's high/low.
_HIGH_SPREAD = 7 * _PIP
_LOW_SPREAD = 6 * _PIP


def _closes() -> list[float]:
    """Cumulative close prices from the hardcoded pip moves."""
    closes: list[float] = []
    running = 0
    for move in _PIP_MOVES:
        running += move
        closes.append(round(_BASE + running * _PIP, 5))
    return closes


# Public arrays (Python lists) for the independent naive implementations.
CLOSES: list[float] = _closes()
HIGHS: list[float] = [round(c + _HIGH_SPREAD, 5) for c in CLOSES]
LOWS: list[float] = [round(c - _LOW_SPREAD, 5) for c in CLOSES]
# Open = previous close (open of the first bar = its own close).
OPENS: list[float] = [CLOSES[0]] + CLOSES[:-1]

N_BARS: int = len(CLOSES)


def reference_ohlc() -> pd.DataFrame:
    """Return the fixed OHLC series as an M1-contract DataFrame.

    Columns ``[time, open, high, low, close, tick_volume]``; ``time`` tz-aware
    UTC at 5-minute spacing; ``tick_volume`` all-NA (as the Tiingo FX feed
    delivers). Oldest row first.
    """
    times = pd.date_range("2024-03-01 00:00", periods=N_BARS, freq="5min", tz="UTC")
    return pd.DataFrame(
        {
            "time": times,
            "open": OPENS,
            "high": HIGHS,
            "low": LOWS,
            "close": CLOSES,
            "tick_volume": pd.array([pd.NA] * N_BARS, dtype="Int64"),
        }
    )
