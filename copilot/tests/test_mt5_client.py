"""Tests for the MT5 data layer (M1).

CI has no live MetaTrader5 terminal, so the ``MetaTrader5`` module is mocked.
These tests assert timeframe mapping, DataFrame shaping/dtypes, row ordering,
tick parsing, and pure candle-close detection — none of which need a terminal.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from copilot.data import candles, mt5_client

# Structured-array dtype matching what MetaTrader5.copy_rates_from_pos returns.
_RATES_DTYPE = np.dtype(
    [
        ("time", "i8"),
        ("open", "f8"),
        ("high", "f8"),
        ("low", "f8"),
        ("close", "f8"),
        ("tick_volume", "i8"),
        ("spread", "i4"),
        ("real_volume", "i8"),
    ]
)

# 2021-01-01 00:00:00 UTC in epoch seconds.
_BASE_EPOCH = 1609459200
_M5 = 300  # seconds per M5 candle


def _make_rates(count: int, descending: bool = False) -> np.ndarray:
    """Build a synthetic MT5 rates array of ``count`` consecutive M5 candles."""
    order = range(count - 1, -1, -1) if descending else range(count)
    rows = [
        (
            _BASE_EPOCH + i * _M5,
            1.1000 + i * 0.0001,  # open
            1.1010 + i * 0.0001,  # high
            1.0990 + i * 0.0001,  # low
            1.1005 + i * 0.0001,  # close
            100 + i,              # tick_volume
            2,                    # spread
            0,                    # real_volume
        )
        for i in order
    ]
    return np.array(rows, dtype=_RATES_DTYPE)


@pytest.fixture
def mock_mt5(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Install a mock MetaTrader5 module and reset connection state."""
    fake = MagicMock(name="MetaTrader5")
    # Give it distinct sentinel timeframe constants used in mapping assertions.
    fake.TIMEFRAME_M5 = "TF_M5"
    fake.TIMEFRAME_M15 = "TF_M15"
    fake.TIMEFRAME_H4 = "TF_H4"
    fake.last_error.return_value = (0, "no error")

    monkeypatch.setattr(mt5_client, "mt5", fake)
    monkeypatch.setattr(mt5_client, "_initialized", False)
    return fake


def test_get_ohlc_columns_and_dtypes(mock_mt5: MagicMock) -> None:
    """get_ohlc returns exactly the expected columns with a UTC datetime time."""
    mock_mt5.copy_rates_from_pos.return_value = _make_rates(5)

    df = mt5_client.get_ohlc("EURUSD", "M5", 5)

    assert list(df.columns) == mt5_client.OHLC_COLUMNS
    assert len(df) == 5
    # time is timezone-aware UTC.
    assert pd.api.types.is_datetime64_any_dtype(df["time"])
    assert str(df["time"].dt.tz) == "UTC"
    # numeric OHLC columns are floats, volume is integer.
    for col in ("open", "high", "low", "close"):
        assert pd.api.types.is_float_dtype(df[col])
    assert pd.api.types.is_integer_dtype(df["tick_volume"])


def test_get_ohlc_maps_timeframe_and_skips_forming_candle(
    mock_mt5: MagicMock,
) -> None:
    """Timeframe string maps to the MT5 constant; start_pos=1 skips bar 0."""
    mock_mt5.copy_rates_from_pos.return_value = _make_rates(10)

    mt5_client.get_ohlc("EURUSD", "M5", 10)

    args, _ = mock_mt5.copy_rates_from_pos.call_args
    symbol, timeframe, start_pos, count = args
    assert symbol == "EURUSD"
    assert timeframe == mock_mt5.TIMEFRAME_M5  # correct constant resolved
    assert start_pos == 1  # exclude the currently forming candle
    assert count == 10


def test_get_ohlc_orders_oldest_to_newest(mock_mt5: MagicMock) -> None:
    """Even if MT5 returns rows newest-first, output is oldest-first."""
    mock_mt5.copy_rates_from_pos.return_value = _make_rates(6, descending=True)

    df = mt5_client.get_ohlc("EURUSD", "M5", 6)

    times = df["time"].tolist()
    assert times == sorted(times), "rows must be ordered oldest -> newest"
    assert df["time"].iloc[0] < df["time"].iloc[-1]


def test_get_ohlc_case_insensitive_timeframe(mock_mt5: MagicMock) -> None:
    """Lowercase timeframe codes resolve the same as uppercase."""
    mock_mt5.copy_rates_from_pos.return_value = _make_rates(3)
    mt5_client.get_ohlc("EURUSD", "h4", 3)
    _, timeframe, _, _ = mock_mt5.copy_rates_from_pos.call_args[0]
    assert timeframe == mock_mt5.TIMEFRAME_H4


def test_get_ohlc_unknown_timeframe_raises(mock_mt5: MagicMock) -> None:
    """An unrecognized timeframe string raises ValueError."""
    with pytest.raises(ValueError, match="Unsupported timeframe"):
        mt5_client.get_ohlc("EURUSD", "X9", 5)


def test_get_ohlc_invalid_count_raises(mock_mt5: MagicMock) -> None:
    """A non-positive count is rejected before any MT5 call."""
    with pytest.raises(ValueError, match="count must be positive"):
        mt5_client.get_ohlc("EURUSD", "M5", 0)
    mock_mt5.copy_rates_from_pos.assert_not_called()


def test_get_ohlc_no_data_raises(mock_mt5: MagicMock) -> None:
    """A None return from the terminal surfaces a clear MT5Error."""
    mock_mt5.copy_rates_from_pos.return_value = None
    with pytest.raises(mt5_client.MT5Error):
        mt5_client.get_ohlc("EURUSD", "M5", 5)


def test_get_last_tick_parses_time_to_utc(mock_mt5: MagicMock) -> None:
    """get_last_tick returns bid/ask and a UTC datetime time."""
    tick = MagicMock()
    tick._asdict.return_value = {
        "time": _BASE_EPOCH,
        "bid": 1.1000,
        "ask": 1.1002,
        "last": 0.0,
        "volume": 1,
    }
    mock_mt5.symbol_info_tick.return_value = tick

    result = mt5_client.get_last_tick("EURUSD")

    assert result["bid"] == 1.1000
    assert result["ask"] == 1.1002
    assert result["time"] == datetime(2021, 1, 1, tzinfo=timezone.utc)


def test_get_last_tick_no_tick_raises(mock_mt5: MagicMock) -> None:
    """A missing tick raises a clear MT5Error."""
    mock_mt5.symbol_info_tick.return_value = None
    with pytest.raises(mt5_client.MT5Error):
        mt5_client.get_last_tick("EURUSD")


def test_connect_idempotent(mock_mt5: MagicMock) -> None:
    """connect() initializes once and is a no-op on subsequent calls."""
    mock_mt5.initialize.return_value = True
    creds = mt5_client.MT5Credentials(
        login=1, password="p", server="s", path="/t"
    )
    assert mt5_client.connect(creds) is True
    assert mt5_client.connect(creds) is True
    mock_mt5.initialize.assert_called_once()


def test_connect_incomplete_credentials_raises(mock_mt5: MagicMock) -> None:
    """connect() with missing credentials raises before touching the terminal."""
    creds = mt5_client.MT5Credentials(login=1)  # missing password/server/path
    with pytest.raises(mt5_client.MT5Error, match="Incomplete MT5 credentials"):
        mt5_client.connect(creds)
    mock_mt5.initialize.assert_not_called()


def test_connect_initialize_failure_raises(mock_mt5: MagicMock) -> None:
    """A failed initialize() surfaces an MT5Error with the terminal error."""
    mock_mt5.initialize.return_value = False
    creds = mt5_client.MT5Credentials(
        login=1, password="p", server="s", path="/t"
    )
    with pytest.raises(mt5_client.MT5Error, match="initialize"):
        mt5_client.connect(creds)


# --- candles.py: pure candle-close detection (no terminal needed) -----------


def test_detect_new_close_first_observation() -> None:
    """First observation (no last_seen) always counts as new."""
    now = datetime(2021, 1, 1, tzinfo=timezone.utc)
    is_new, new_time = candles.detect_new_close(now, None)
    assert is_new is True
    assert new_time == now


def test_detect_new_close_newer_candle() -> None:
    """A strictly newer closed candle is detected as new."""
    prev = datetime(2021, 1, 1, 0, 0, tzinfo=timezone.utc)
    latest = prev + timedelta(minutes=5)
    is_new, new_time = candles.detect_new_close(latest, prev)
    assert is_new is True
    assert new_time == latest


def test_detect_new_close_same_candle() -> None:
    """The same timestamp is not a new candle."""
    t = datetime(2021, 1, 1, 0, 5, tzinfo=timezone.utc)
    is_new, new_time = candles.detect_new_close(t, t)
    assert is_new is False
    assert new_time == t


def test_is_new_candle_closed_with_injected_time_skips_mt5() -> None:
    """Injecting latest_closed_time avoids any MT5 call (pure path)."""
    prev = datetime(2021, 1, 1, 0, 0, tzinfo=timezone.utc)
    latest = prev + timedelta(minutes=5)
    is_new, new_time = candles.is_new_candle_closed(
        "EURUSD", "M5", prev, latest_closed_time=latest
    )
    assert is_new is True
    assert new_time == latest
