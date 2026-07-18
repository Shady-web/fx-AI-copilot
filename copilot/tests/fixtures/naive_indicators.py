"""Independent, deliberately-naive indicator implementations for validation.

These are written from the textbook definitions, optimized for obviousness, not
speed — and written separately from the M2 engine. Layer-1 validation asserts
that the M2 (pandas/numpy) implementation and these agree to tight tolerance,
including the warmup bars where seeding conventions silently diverge.

Conventions (must match M2, which uses pandas ``ewm(adjust=False)``):

- EMA / Wilder smoothing recurse with ``y[i] = a*x[i] + (1-a)*y[i-1]``, seeded
  at the **first value** (not an SMA of the first ``length`` bars), and the
  first ``length`` valid observations are masked to ``NaN`` (``min_periods``).
- EMA uses ``a = 2/(length+1)``; Wilder (RSI/ATR) uses ``a = 1/length``.

All functions operate on plain Python lists of floats, using ``float('nan')``
for undefined values.
"""

from __future__ import annotations

import math

NAN = float("nan")


def _isnan(x: float) -> bool:
    return isinstance(x, float) and math.isnan(x)


def ewm_adjust_false(
    values: list[float], alpha: float, min_periods: int
) -> list[float]:
    """Recursive EWMA (adjust=False), seeded at the first non-NaN value.

    Mirrors ``pandas.Series.ewm(alpha=alpha, adjust=False,
    min_periods=min_periods).mean()``: leading NaNs are skipped for seeding, the
    recursion starts at the first valid value, and an output is only produced
    once ``min_periods`` non-NaN observations have been seen.
    """
    out: list[float] = [NAN] * len(values)
    prev: float | None = None
    count = 0
    for i, value in enumerate(values):
        if _isnan(value):
            out[i] = NAN
            continue
        if prev is None:
            prev = value  # seed at first value
        else:
            prev = alpha * value + (1.0 - alpha) * prev
        count += 1
        out[i] = prev if count >= min_periods else NAN
    return out


def naive_sma(prices: list[float], length: int) -> list[float]:
    """Simple moving average; first ``length-1`` bars are NaN."""
    out: list[float] = [NAN] * len(prices)
    for i in range(len(prices)):
        if i + 1 >= length:
            window = prices[i - length + 1 : i + 1]
            out[i] = sum(window) / length
    return out


def naive_ema(prices: list[float], length: int) -> list[float]:
    """EMA with alpha = 2/(length+1), first-value seeded, NaN until length."""
    return ewm_adjust_false(prices, 2.0 / (length + 1), length)


def naive_wilder(values: list[float], length: int) -> list[float]:
    """Wilder's smoothing (RMA): EWMA with alpha = 1/length."""
    return ewm_adjust_false(values, 1.0 / length, length)


def naive_rsi(closes: list[float], length: int) -> list[float]:
    """Wilder's RSI. Gains/losses from bar-to-bar close deltas."""
    n = len(closes)
    gains: list[float] = [NAN] * n
    losses: list[float] = [NAN] * n
    for i in range(1, n):
        delta = closes[i] - closes[i - 1]
        gains[i] = delta if delta > 0 else 0.0
        losses[i] = -delta if delta < 0 else 0.0

    avg_gain = naive_wilder(gains, length)
    avg_loss = naive_wilder(losses, length)

    out: list[float] = [NAN] * n
    for i in range(n):
        ag, al = avg_gain[i], avg_loss[i]
        if _isnan(ag) or _isnan(al):
            out[i] = NAN
        elif al == 0.0:
            out[i] = 100.0  # no losses -> RSI is 100 by definition
        else:
            rs = ag / al
            out[i] = 100.0 - 100.0 / (1.0 + rs)
    return out


def naive_true_range(
    highs: list[float], lows: list[float], closes: list[float]
) -> list[float]:
    """True Range: max(high-low, |high-prev_close|, |low-prev_close|).

    The first bar has no previous close, so TR[0] = high[0] - low[0].
    """
    n = len(highs)
    out: list[float] = [NAN] * n
    out[0] = highs[0] - lows[0]
    for i in range(1, n):
        prev_close = closes[i - 1]
        out[i] = max(
            highs[i] - lows[i],
            abs(highs[i] - prev_close),
            abs(lows[i] - prev_close),
        )
    return out


def naive_atr(
    highs: list[float], lows: list[float], closes: list[float], length: int
) -> list[float]:
    """Average True Range = Wilder's smoothing of True Range."""
    return naive_wilder(naive_true_range(highs, lows, closes), length)


def naive_macd(
    closes: list[float], fast: int, slow: int, signal: int
) -> tuple[list[float], list[float], list[float]]:
    """MACD line, signal line, histogram.

    line = EMA(close, fast) - EMA(close, slow); signal = EMA(line, signal)
    seeded off the **MACD line** (not price); histogram = line - signal.
    """
    ema_fast = naive_ema(closes, fast)
    ema_slow = naive_ema(closes, slow)
    line: list[float] = [
        (ema_fast[i] - ema_slow[i])
        if not (_isnan(ema_fast[i]) or _isnan(ema_slow[i]))
        else NAN
        for i in range(len(closes))
    ]
    signal_line = ewm_adjust_false(line, 2.0 / (signal + 1), signal)
    hist: list[float] = [
        (line[i] - signal_line[i])
        if not (_isnan(line[i]) or _isnan(signal_line[i]))
        else NAN
        for i in range(len(closes))
    ]
    return line, signal_line, hist
