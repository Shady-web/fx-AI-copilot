"""M2.5 — indicator validation (Layer 1: formula correctness on fixed data).

Each M2 indicator is validated against an *independently written* naive
implementation on a fixed OHLC series — agreement to 1e-9 across all bars,
including the warmup window where seeding conventions silently diverge. Known
traps (Wilder vs. EMA smoothing, True-Range prev-close, EMA seeding, MACD
signal seeded off the MACD line) are asserted explicitly.

Fully deterministic and offline — passes in CI with no API token present.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from copilot.indicators import engine
from copilot.tests.fixtures import naive_indicators as naive
from copilot.tests.fixtures.reference_series import (
    CLOSES,
    HIGHS,
    LOWS,
    reference_ohlc,
)

# Tight tolerance: the two implementations share inputs, so agreement should be
# near float precision. 1e-9 catches any real formula divergence.
_ATOL = 1e-9


def _assert_lists_close(
    actual: list[float], expected: list[float], atol: float = _ATOL
) -> None:
    """Assert two float lists match elementwise, treating NaN positions as equal."""
    assert len(actual) == len(expected), "length mismatch"
    for i, (a, e) in enumerate(zip(actual, expected)):
        a_nan = isinstance(a, float) and math.isnan(a)
        e_nan = isinstance(e, float) and math.isnan(e)
        if a_nan or e_nan:
            assert a_nan and e_nan, f"NaN mismatch at bar {i}: actual={a}, expected={e}"
        else:
            assert abs(a - e) <= atol, f"bar {i}: actual={a}, expected={e}"


def _column(specs: list[dict], column: str) -> list[float]:
    """Run M2 compute and return one output column as a Python list."""
    out = engine.compute(reference_ohlc(), specs)
    return out[column].tolist()


# --- SMA (control) ---------------------------------------------------------- #


def test_sma_matches_naive() -> None:
    """SMA matches the naive rolling mean, including warmup NaNs."""
    actual = _column([{"name": "sma", "params": {"length": 20}}], "sma_20")
    expected = naive.naive_sma(CLOSES, 20)
    _assert_lists_close(actual, expected)


# --- EMA + seeding ---------------------------------------------------------- #


def test_ema_matches_naive_including_warmup() -> None:
    """EMA matches the naive recursion across every bar (warmup included)."""
    actual = _column([{"name": "ema", "params": {"length": 21}}], "ema_21")
    expected = naive.naive_ema(CLOSES, 21)
    _assert_lists_close(actual, expected)


def test_ema_is_first_value_seeded_not_sma_seeded() -> None:
    """The first non-NaN EMA is first-value-seeded (adjust=False), not SMA-seeded.

    This pins the seeding convention — the exact place implementations diverge.
    """
    length = 21
    actual = _column([{"name": "ema", "params": {"length": length}}], f"ema_{length}")

    # First length-1 bars are NaN; the first defined value is at index length-1.
    assert all(math.isnan(v) for v in actual[: length - 1])
    first_defined = actual[length - 1]
    assert not math.isnan(first_defined)

    # First-value-seeded recursion (what M2 does) reproduces it exactly...
    alpha = 2.0 / (length + 1)
    seeded = CLOSES[0]
    for i in range(1, length):
        seeded = alpha * CLOSES[i] + (1.0 - alpha) * seeded
    assert abs(first_defined - seeded) <= _ATOL

    # ...and it differs from an SMA-seeded variant (seed = mean of first length).
    sma_seed = sum(CLOSES[:length]) / length
    assert abs(first_defined - sma_seed) > 1e-6


# --- RSI: Wilder, not EMA --------------------------------------------------- #


def test_rsi_matches_naive_wilder() -> None:
    """RSI matches the naive Wilder implementation across all bars."""
    actual = _column([{"name": "rsi", "params": {"length": 14}}], "rsi_14")
    expected = naive.naive_rsi(CLOSES, 14)
    _assert_lists_close(actual, expected)


def test_rsi_uses_wilder_not_standard_ema() -> None:
    """RSI must use Wilder (alpha=1/length), NOT standard EMA (2/(length+1)).

    Build an EMA-smoothed RSI variant and confirm M2 does NOT match it, while
    the Wilder variant does — isolating the smoothing choice.
    """
    length = 14
    actual = _column([{"name": "rsi", "params": {"length": length}}], f"rsi_{length}")

    # Wilder variant (correct) matches.
    _assert_lists_close(actual, naive.naive_rsi(CLOSES, length))

    # EMA-smoothed variant: same gains/losses but smoothed with 2/(length+1).
    n = len(CLOSES)
    gains = [float("nan")] + [max(CLOSES[i] - CLOSES[i - 1], 0.0) for i in range(1, n)]
    losses = [float("nan")] + [max(CLOSES[i - 1] - CLOSES[i], 0.0) for i in range(1, n)]
    ema_gain = naive.ewm_adjust_false(gains, 2.0 / (length + 1), length)
    ema_loss = naive.ewm_adjust_false(losses, 2.0 / (length + 1), length)
    ema_rsi = []
    for ag, al in zip(ema_gain, ema_loss):
        if math.isnan(ag) or math.isnan(al):
            ema_rsi.append(float("nan"))
        elif al == 0.0:
            ema_rsi.append(100.0)
        else:
            ema_rsi.append(100.0 - 100.0 / (1.0 + ag / al))

    # They must differ on at least one defined bar (proves it isn't EMA-smoothed).
    diffs = [
        abs(a - e)
        for a, e in zip(actual, ema_rsi)
        if not (math.isnan(a) or math.isnan(e))
    ]
    assert max(diffs) > 1e-6, "RSI appears EMA-smoothed, not Wilder"


def test_rsi_stays_in_bounds() -> None:
    """RSI is always within [0, 100]."""
    actual = _column([{"name": "rsi", "params": {"length": 14}}], "rsi_14")
    for v in actual:
        if not math.isnan(v):
            assert 0.0 <= v <= 100.0


# --- ATR: Wilder + True Range with prev close ------------------------------- #


def test_atr_matches_naive_wilder() -> None:
    """ATR matches the naive Wilder-smoothed True Range across all bars."""
    actual = _column([{"name": "atr", "params": {"length": 14}}], "atr_14")
    expected = naive.naive_atr(HIGHS, LOWS, CLOSES, 14)
    _assert_lists_close(actual, expected)


def test_atr_true_range_includes_prev_close() -> None:
    """True Range must include the previous close, not just high-low.

    On this series some bars have a prev-close gap exceeding high-low, so an
    ATR that ignored the previous close would differ from M2.
    """
    length = 14
    actual = _column([{"name": "atr", "params": {"length": length}}], f"atr_{length}")

    # Correct TR (with prev close) matches.
    _assert_lists_close(actual, naive.naive_atr(HIGHS, LOWS, CLOSES, length))

    # Wrong TR = high-low only; Wilder-smoothed. Must differ from M2.
    hl_only = [HIGHS[i] - LOWS[i] for i in range(len(CLOSES))]
    wrong_atr = naive.naive_wilder(hl_only, length)
    diffs = [
        abs(a - w)
        for a, w in zip(actual, wrong_atr)
        if not (math.isnan(a) or math.isnan(w))
    ]
    assert max(diffs) > 1e-9, "ATR ignores the previous close in True Range"


def test_atr_uses_wilder_not_standard_ema() -> None:
    """ATR smoothing is Wilder (1/length), not standard EMA (2/(length+1))."""
    length = 14
    actual = _column([{"name": "atr", "params": {"length": length}}], f"atr_{length}")
    tr = naive.naive_true_range(HIGHS, LOWS, CLOSES)
    ema_atr = naive.ewm_adjust_false(tr, 2.0 / (length + 1), length)
    diffs = [
        abs(a - e)
        for a, e in zip(actual, ema_atr)
        if not (math.isnan(a) or math.isnan(e))
    ]
    assert max(diffs) > 1e-9, "ATR appears EMA-smoothed, not Wilder"


# --- MACD: line/signal/hist, signal seeded off the MACD line ---------------- #


def test_macd_matches_naive() -> None:
    """MACD line, signal, and histogram all match the naive implementation."""
    specs = [{"name": "macd", "params": {"fast": 12, "slow": 26, "signal": 9}}]
    out = engine.compute(reference_ohlc(), specs)
    line, signal, hist = naive.naive_macd(CLOSES, 12, 26, 9)

    _assert_lists_close(out["macd_12_26_9"].tolist(), line)
    _assert_lists_close(out["macd_12_26_9_signal"].tolist(), signal)
    _assert_lists_close(out["macd_12_26_9_hist"].tolist(), hist)


def test_macd_signal_seeded_off_macd_line_not_price() -> None:
    """The signal EMA is seeded off the MACD line, not the price series.

    A signal seeded off the MACD line only becomes defined once the MACD line
    is defined (index slow-1) plus its own warmup (signal-1) — i.e. at
    slow+signal-2. A signal (wrongly) EMA'd off price would start far earlier.
    """
    fast, slow, signal = 12, 26, 9
    specs = [{"name": "macd", "params": {"fast": fast, "slow": slow, "signal": signal}}]
    out = engine.compute(reference_ohlc(), specs)
    signal_col = out["macd_12_26_9_signal"].tolist()

    first_defined = next(
        i for i, v in enumerate(signal_col) if not math.isnan(v)
    )
    assert first_defined == slow + signal - 2  # seeded off the MACD line


# --- VWAP: unavailable on a volumeless feed --------------------------------- #


def test_vwap_raises_clear_error_no_volume() -> None:
    """VWAP raises a clear error on the Tiingo FX series (no volume)."""
    with pytest.raises(ValueError, match="VWAP requires a volume-bearing data source"):
        engine.compute(reference_ohlc(), [{"name": "vwap"}])


# --- multi-indicator sanity on the reference series ------------------------- #


def test_all_indicators_compute_together() -> None:
    """The full non-VWAP indicator set computes in one pass without error."""
    specs = [
        {"name": "sma", "params": {"length": 20}},
        {"name": "ema", "params": {"length": 21}},
        {"name": "rsi", "params": {"length": 14}},
        {"name": "atr", "params": {"length": 14}},
        {"name": "macd", "params": {"fast": 12, "slow": 26, "signal": 9}},
    ]
    out = engine.compute(reference_ohlc(), specs)
    for col in ["sma_20", "ema_21", "rsi_14", "atr_14", "macd_12_26_9"]:
        assert col in out.columns
