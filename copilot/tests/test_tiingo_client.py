"""Tests for the Tiingo FX data layer — HTTP fully mocked, no live calls."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import pytest
import requests

from copilot.data import tiingo_client


class _FakeResponse:
    """Minimal stand-in for a ``requests`` Response."""

    def __init__(self, json_data: Any, status_code: int = 200) -> None:
        self._json = json_data
        self.status_code = status_code
        self.text = str(json_data)

    def json(self) -> Any:
        return self._json

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Patch requests.get with a recorder; reset cache/throttle/token."""
    calls: dict[str, Any] = {"url": None, "params": None, "response": None}

    def fake_get(url: str, params: dict | None = None, timeout: float = 0):
        calls["url"] = url
        calls["params"] = params
        return calls["response"]

    monkeypatch.setattr(tiingo_client.requests, "get", fake_get)
    monkeypatch.setattr(tiingo_client, "_MIN_REQUEST_INTERVAL_SEC", 0.0)
    monkeypatch.setenv("TIINGO_API_TOKEN", "test-token")
    tiingo_client.clear_cache()
    return calls


def _closed_starts(n: int, tf_min: int = 5) -> list[datetime]:
    """N consecutive candle start-times, all safely in the past (closed)."""
    # Anchor a few periods back from now so every bar's period has elapsed.
    newest_start = datetime.now(timezone.utc).replace(
        second=0, microsecond=0
    ) - timedelta(minutes=tf_min * 3)
    return [newest_start - timedelta(minutes=tf_min * i) for i in range(n - 1, -1, -1)]


def _payload(starts: list[datetime]) -> list[dict[str, Any]]:
    """Build a Tiingo-shaped FX prices payload from candle start-times."""
    rows = []
    for i, start in enumerate(starts):
        base = 1.1000 + i * 0.0001
        rows.append(
            {
                "date": start.isoformat(),
                "ticker": "eurusd",
                "open": base,
                "high": base + 0.0010,
                "low": base - 0.0010,
                "close": base + 0.0005,
            }
        )
    return rows


def test_timeframe_maps_to_resamplefreq(captured: dict[str, Any]) -> None:
    """Internal timeframe codes map to Tiingo resampleFreq values."""
    captured["response"] = _FakeResponse(_payload(_closed_starts(5)))
    tiingo_client.get_ohlc("EURUSD", "M5", 5)
    assert captured["params"]["resampleFreq"] == "5min"

    tiingo_client.clear_cache()
    captured["response"] = _FakeResponse(_payload(_closed_starts(5, tf_min=240)))
    tiingo_client.get_ohlc("EURUSD", "H4", 5)
    assert captured["params"]["resampleFreq"] == "4hour"


@pytest.mark.parametrize("symbol", ["EURUSD", "EUR_USD", "eur/usd", "eurusd"])
def test_symbol_normalization(captured: dict[str, Any], symbol: str) -> None:
    """All common symbol forms resolve to Tiingo's lowercase ticker in the URL."""
    captured["response"] = _FakeResponse(_payload(_closed_starts(3)))
    tiingo_client.get_ohlc(symbol, "M5", 3)
    assert captured["url"].endswith("/eurusd/prices")


def test_startdate_always_sent(captured: dict[str, Any]) -> None:
    """A startDate is always included (never an unbounded request)."""
    captured["response"] = _FakeResponse(_payload(_closed_starts(3)))
    tiingo_client.get_ohlc("EURUSD", "M5", 3)
    assert "startDate" in captured["params"] and captured["params"]["startDate"]


def test_utc_parsing_and_columns(captured: dict[str, Any]) -> None:
    """Output has the contract columns with a tz-aware UTC time."""
    captured["response"] = _FakeResponse(_payload(_closed_starts(5)))
    df = tiingo_client.get_ohlc("EURUSD", "M5", 5)
    assert list(df.columns) == tiingo_client.OHLC_COLUMNS
    assert str(df["time"].dt.tz) == "UTC"
    assert pd.api.types.is_datetime64_any_dtype(df["time"])


def test_orders_oldest_to_newest(captured: dict[str, Any]) -> None:
    """Even if the payload is newest-first, output is oldest-first."""
    starts = _closed_starts(6)
    captured["response"] = _FakeResponse(_payload(list(reversed(starts))))
    df = tiingo_client.get_ohlc("EURUSD", "M5", 6)
    times = df["time"].tolist()
    assert times == sorted(times)


def test_count_trimming(captured: dict[str, Any]) -> None:
    """More candles than requested are trimmed to the last ``count``."""
    captured["response"] = _FakeResponse(_payload(_closed_starts(20)))
    df = tiingo_client.get_ohlc("EURUSD", "M5", 5)
    assert len(df) == 5


def test_tick_volume_present_but_null(captured: dict[str, Any]) -> None:
    """tick_volume exists to honor the contract but is entirely NA."""
    captured["response"] = _FakeResponse(_payload(_closed_starts(5)))
    df = tiingo_client.get_ohlc("EURUSD", "M5", 5)
    assert "tick_volume" in df.columns
    assert df["tick_volume"].isna().all()


def test_forming_candle_dropped(captured: dict[str, Any]) -> None:
    """A still-forming trailing candle (period end in the future) is dropped."""
    closed = _closed_starts(4)
    # A bar that started 2 minutes ago on M5 is still forming (ends in ~3 min).
    forming_start = datetime.now(timezone.utc).replace(
        second=0, microsecond=0
    ) - timedelta(minutes=2)
    starts = closed + [forming_start]
    captured["response"] = _FakeResponse(_payload(starts))

    df = tiingo_client.get_ohlc("EURUSD", "M5", 10)
    result_times = set(df["time"])
    assert pd.Timestamp(forming_start) not in result_times
    assert len(df) == 4  # only the closed bars remain


def test_empty_response_raises_clear_error(captured: dict[str, Any]) -> None:
    """An empty [] surfaces a clear market-closed error, not an IndexError."""
    captured["response"] = _FakeResponse([])
    with pytest.raises(tiingo_client.TiingoError, match="empty|closed"):
        tiingo_client.get_ohlc("EURUSD", "M5", 5)


def test_rate_limit_429_surfaces(captured: dict[str, Any]) -> None:
    """HTTP 429 raises the dedicated rate-limit error with a clear message."""
    captured["response"] = _FakeResponse({"detail": "Too Many Requests"}, status_code=429)
    with pytest.raises(tiingo_client.TiingoRateLimitError, match="429"):
        tiingo_client.get_ohlc("EURUSD", "M5", 5)


def test_missing_token_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no token configured, get_ohlc raises a clear error before any call."""
    monkeypatch.delenv("TIINGO_API_TOKEN", raising=False)
    monkeypatch.setattr(tiingo_client, "_MIN_REQUEST_INTERVAL_SEC", 0.0)
    tiingo_client.clear_cache()
    # Point the loader at a nonexistent .env so no stray token is picked up.
    monkeypatch.setattr(
        tiingo_client, "load_token", lambda *a, **k: None
    )
    with pytest.raises(tiingo_client.TiingoError, match="token"):
        tiingo_client.get_ohlc("EURUSD", "M5", 5)


def test_bad_timeframe_raises(captured: dict[str, Any]) -> None:
    """An unknown timeframe raises ValueError before any request."""
    with pytest.raises(ValueError, match="Unsupported timeframe"):
        tiingo_client.get_ohlc("EURUSD", "X9", 5)


def test_invalid_count_raises(captured: dict[str, Any]) -> None:
    """A non-positive count is rejected up front."""
    with pytest.raises(ValueError, match="count must be positive"):
        tiingo_client.get_ohlc("EURUSD", "M5", 0)


def test_cache_avoids_second_request(captured: dict[str, Any]) -> None:
    """A repeat call within the TTL reuses the cached frame (no 2nd request)."""
    captured["response"] = _FakeResponse(_payload(_closed_starts(5)))
    tiingo_client.get_ohlc("EURUSD", "M5", 5)
    # Swap the response to empty; if the cache is used, we still get data.
    captured["response"] = _FakeResponse([])
    df = tiingo_client.get_ohlc("EURUSD", "M5", 5)
    assert len(df) == 5  # served from cache, not the empty response


def test_get_last_tick_from_top_endpoint(captured: dict[str, Any]) -> None:
    """get_last_tick returns bid/ask/time from the top-of-book endpoint."""
    quote_time = datetime(2024, 1, 15, 9, 0, tzinfo=timezone.utc)
    captured["response"] = _FakeResponse(
        [{"ticker": "eurusd", "bidPrice": 1.1000, "askPrice": 1.1002,
          "quoteTimestamp": quote_time.isoformat()}]
    )
    tick = tiingo_client.get_last_tick("EURUSD")
    assert tick["bid"] == 1.1000
    assert tick["ask"] == 1.1002
    assert tick["time"] == quote_time
    assert tick["degraded"] is False
