"""Deterministic tests for the indicator engine (M2).

All fixtures are hardcoded OHLC frames (no network), so computed values are
reproducible. RSI and EMA are asserted against hand-computed known-good
numbers; the rest are checked for shape, warmup behavior, and anchoring.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from copilot.indicators import engine


def _frame(closes: list[float], *, start: str = "2021-01-01 00:00") -> pd.DataFrame:
    """Build a minimal OHLC frame from a list of closes (H/L bracket close)."""
    n = len(closes)
    times = pd.date_range(start=start, periods=n, freq="5min", tz="UTC")
    close = pd.Series(closes, dtype="float64")
    return pd.DataFrame(
        {
            "time": times,
            "open": close.shift(1).fillna(close),
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "tick_volume": pd.Series(range(100, 100 + n), dtype="int64"),
        }
    )


# --- EMA: hand-computed, adjust=False, alpha = 2/(length+1) = 0.5 for len 3 --


def test_ema_known_good_values() -> None:
    """EMA(length=3) matches the hand-run recursion, NaN during warmup."""
    df = _frame([10, 11, 12, 13, 14, 13, 12, 15])
    out = engine.compute(df, [{"name": "ema", "params": {"length": 3}}])

    ema = out["ema_3"]
    # min_periods=3 -> first two rows are NaN.
    assert ema.iloc[0] != ema.iloc[0]  # NaN
    assert ema.iloc[1] != ema.iloc[1]  # NaN
    # y2 = 0.5*12 + 0.5*(0.5*11 + 0.5*10) = 11.25, then recurse.
    assert ema.iloc[2] == pytest.approx(11.25)
    assert ema.iloc[3] == pytest.approx(12.125)
    assert ema.iloc[4] == pytest.approx(13.0625)
    assert ema.iloc[7] == pytest.approx(13.7578125)


# --- RSI: known-good anchors (pure up = 100, pure down = 0) + bounds ---------


def test_rsi_pure_uptrend_is_100() -> None:
    """A strictly rising series has RSI 100 once the lookback is satisfied."""
    df = _frame([1, 2, 3, 4, 5, 6])
    out = engine.compute(df, [{"name": "rsi", "params": {"length": 3}}])
    rsi = out["rsi_3"]

    assert rsi.iloc[:3].isna().all()  # warmup
    assert np.allclose(rsi.iloc[3:].to_numpy(), 100.0)


def test_rsi_pure_downtrend_is_0() -> None:
    """A strictly falling series has RSI 0 once the lookback is satisfied."""
    df = _frame([6, 5, 4, 3, 2, 1])
    out = engine.compute(df, [{"name": "rsi", "params": {"length": 3}}])
    rsi = out["rsi_3"]

    assert rsi.iloc[:3].isna().all()
    assert np.allclose(rsi.iloc[3:].to_numpy(), 0.0)


def test_rsi_stays_within_bounds() -> None:
    """RSI is always within [0, 100] on a mixed series."""
    df = _frame([10, 11, 10.5, 12, 11.5, 13, 12, 14, 13, 15])
    out = engine.compute(df, [{"name": "rsi", "params": {"length": 5}}])
    rsi = out["rsi_5"].dropna()
    assert ((rsi >= 0.0) & (rsi <= 100.0)).all()


# --- Copy semantics / errors / warmup ---------------------------------------


def test_compute_returns_copy_input_unchanged() -> None:
    """compute never mutates the input frame."""
    df = _frame([10, 11, 12, 13, 14])
    before_cols = list(df.columns)
    snapshot = df.copy(deep=True)

    out = engine.compute(df, [{"name": "ema", "params": {"length": 3}}])

    assert list(df.columns) == before_cols  # no new column on the input
    pd.testing.assert_frame_equal(df, snapshot)
    assert "ema_3" in out.columns
    assert out is not df


def test_unknown_indicator_raises_valueerror() -> None:
    """An unknown indicator name lists the supported ones."""
    df = _frame([10, 11, 12])
    with pytest.raises(ValueError, match="Unknown indicator"):
        engine.compute(df, [{"name": "does_not_exist"}])


def test_insufficient_lookback_gives_leading_nans_no_error() -> None:
    """RSI length 14 on 8 rows produces NaNs (all leading), never an error."""
    df = _frame([10, 11, 12, 13, 14, 13, 12, 11])
    out = engine.compute(df, [{"name": "rsi", "params": {"length": 14}}])
    assert "rsi_14" in out.columns
    assert out["rsi_14"].isna().all()  # not enough data -> all NaN, no crash


def test_empty_specs_returns_unchanged_copy() -> None:
    """An empty specs list returns an unchanged copy of the frame."""
    df = _frame([10, 11, 12])
    out = engine.compute(df, [])
    pd.testing.assert_frame_equal(out, df)
    assert out is not df


def test_duplicate_output_columns_raise() -> None:
    """Two specs writing the same column raise a clear error."""
    df = _frame([10, 11, 12, 13])
    specs = [
        {"name": "ema", "params": {"length": 3}, "column": "dup"},
        {"name": "sma", "params": {"length": 3}, "column": "dup"},
    ]
    with pytest.raises(ValueError, match="Duplicate output column"):
        engine.compute(df, specs)


def test_duplicate_default_columns_raise() -> None:
    """Two identical specs collide on their default column name."""
    df = _frame([10, 11, 12, 13])
    specs = [
        {"name": "ema", "params": {"length": 3}},
        {"name": "ema", "params": {"length": 3}},
    ]
    with pytest.raises(ValueError, match="Duplicate output column"):
        engine.compute(df, specs)


# --- Multi-spec / MACD / ATR / VWAP -----------------------------------------


def test_multi_spec_appends_all_columns() -> None:
    """Several specs in one call append every expected column."""
    df = _frame([10, 11, 12, 13, 14, 13, 12, 15, 16, 14, 13, 12, 15, 17])
    specs = [
        {"name": "rsi", "params": {"length": 14}},
        {"name": "ema", "params": {"length": 5}},
        {"name": "sma", "params": {"length": 5}},
        {"name": "atr", "params": {"length": 5}},
        {"name": "macd", "params": {"fast": 3, "slow": 6, "signal": 4}},
        {"name": "vwap"},
    ]
    out = engine.compute(df, specs)

    for col in [
        "rsi_14",
        "ema_5",
        "sma_5",
        "atr_5",
        "macd_3_6_4",
        "macd_3_6_4_signal",
        "macd_3_6_4_hist",
        "vwap",
    ]:
        assert col in out.columns, f"missing {col}"
    # Original OHLC columns are preserved.
    assert {"time", "open", "high", "low", "close", "tick_volume"} <= set(out.columns)


def test_macd_histogram_is_line_minus_signal() -> None:
    """MACD histogram equals macd line minus signal line where both defined."""
    df = _frame([float(x) for x in range(1, 21)])
    out = engine.compute(
        df, [{"name": "macd", "params": {"fast": 3, "slow": 6, "signal": 4}}]
    )
    line = out["macd_3_6_4"]
    signal = out["macd_3_6_4_signal"]
    hist = out["macd_3_6_4_hist"]
    mask = line.notna() & signal.notna()
    assert np.allclose((line - signal)[mask], hist[mask])


def test_custom_column_name_override() -> None:
    """A spec 'column' overrides the default single-output name."""
    df = _frame([10, 11, 12, 13])
    out = engine.compute(
        df, [{"name": "rsi", "params": {"length": 2}, "column": "my_rsi"}]
    )
    assert "my_rsi" in out.columns
    assert "rsi_2" not in out.columns


def test_vwap_session_anchoring_resets_daily() -> None:
    """VWAP is a running volume-weighted price that resets each UTC day."""
    # Two rows on day 1, two on day 2. Constant tick_volume for easy math.
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(
                [
                    "2021-01-01 00:00",
                    "2021-01-01 00:05",
                    "2021-01-02 00:00",
                    "2021-01-02 00:05",
                ],
                utc=True,
            ),
            "open": [10.0, 12.0, 20.0, 22.0],
            "high": [11.0, 13.0, 21.0, 23.0],
            "low": [9.0, 11.0, 19.0, 21.0],
            "close": [10.0, 12.0, 20.0, 22.0],
            "tick_volume": [100, 100, 100, 100],
        }
    )
    out = engine.compute(df, [{"name": "vwap"}])
    vwap = out["vwap"]

    # Day 1: tp = 10, then (10+12)/2 = 11.
    assert vwap.iloc[0] == pytest.approx(10.0)
    assert vwap.iloc[1] == pytest.approx(11.0)
    # Day 2 resets: tp = 20, then (20+22)/2 = 21.
    assert vwap.iloc[2] == pytest.approx(20.0)
    assert vwap.iloc[3] == pytest.approx(21.0)


def test_vwap_broker_offset_shifts_session_boundary() -> None:
    """A broker offset moves the daily reset off the UTC midnight boundary."""
    # Broker on UTC+2: broker midnight is 22:00 UTC. The 22:00 UTC candle
    # should therefore START a new session rather than continue the prior one.
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(
                [
                    "2021-01-01 21:55",  # broker 23:55 -> session of Jan 1 (broker)
                    "2021-01-01 22:00",  # broker 00:00 -> NEW session (Jan 2 broker)
                    "2021-01-01 22:05",  # broker 00:05 -> same new session
                ],
                utc=True,
            ),
            "open": [10.0, 20.0, 22.0],
            "high": [11.0, 21.0, 23.0],
            "low": [9.0, 19.0, 21.0],
            "close": [10.0, 20.0, 22.0],
            "tick_volume": [100, 100, 100],
        }
    )
    out = engine.compute(
        df, [{"name": "vwap", "params": {"session_offset_hours": 2}}]
    )
    vwap = out["vwap"]
    # First candle is its own session.
    assert vwap.iloc[0] == pytest.approx(10.0)
    # 22:00 UTC resets: tp=20, then (20+22)/2 = 21 — NOT blended with the 10.
    assert vwap.iloc[1] == pytest.approx(20.0)
    assert vwap.iloc[2] == pytest.approx(21.0)


def test_vwap_raises_when_volume_all_null() -> None:
    """VWAP raises a clear error when tick_volume is entirely null (Tiingo FX)."""
    df = _frame([10, 11, 12, 13])
    # Simulate the Tiingo FX contract: tick_volume present but entirely NA.
    df["tick_volume"] = pd.array([pd.NA] * len(df), dtype="Int64")
    with pytest.raises(ValueError, match="VWAP requires a volume-bearing data source"):
        engine.compute(df, [{"name": "vwap"}])


def test_vwap_raises_when_volume_column_missing() -> None:
    """VWAP raises the same clear error when tick_volume is absent entirely."""
    df = _frame([10, 11, 12, 13]).drop(columns=["tick_volume"])
    with pytest.raises(ValueError, match="VWAP requires a volume-bearing data source"):
        engine.compute(df, [{"name": "vwap"}])


def test_atr_positive_with_leading_nan() -> None:
    """ATR is NaN during warmup then strictly positive."""
    df = _frame([10, 11, 12, 11, 13, 12, 14, 13])
    out = engine.compute(df, [{"name": "atr", "params": {"length": 3}}])
    atr = out["atr_3"]
    assert atr.iloc[:2].isna().all()
    assert (atr.dropna() > 0).all()


def test_supported_indicators_registry() -> None:
    """The registry exposes the M2 indicator set."""
    assert set(engine.supported_indicators()) >= {
        "rsi",
        "ema",
        "sma",
        "macd",
        "atr",
        "vwap",
    }
