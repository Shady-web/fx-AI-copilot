"""Tests for candle-close detection (pure, no network)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from copilot.data import candles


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


def test_is_new_candle_closed_with_injected_time_skips_fetch() -> None:
    """Injecting latest_closed_time avoids any network call (pure path)."""
    prev = datetime(2021, 1, 1, 0, 0, tzinfo=timezone.utc)
    latest = prev + timedelta(minutes=5)
    is_new, new_time = candles.is_new_candle_closed(
        "EURUSD", "M5", prev, latest_closed_time=latest
    )
    assert is_new is True
    assert new_time == latest
