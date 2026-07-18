"""Tiingo FX data layer — the copilot's forex OHLC + quote source.

Cross-platform, REST-based, email-only signup — no broker account. Poll-based:
callers pull the last N *closed* candles or the latest quote on demand.

Public interface (kept identical to the old data layer so the indicator and
rule engines are untouched):

- ``get_ohlc(symbol, timeframe, count) -> pd.DataFrame`` with columns
  ``[time, open, high, low, close, tick_volume]``, ``time`` tz-aware UTC,
  oldest→newest.
- ``get_last_tick(symbol) -> dict``.

Tiingo FX specifics baked in here:

- Ticker is lowercase with no separator (``eurusd``); :func:`normalize_symbol`
  accepts ``EURUSD`` / ``EUR_USD`` / ``eurusd``.
- ``resampleFreq`` uses forms like ``5min`` / ``1hour`` / ``1day``.
- **There is no volume field.** ``tick_volume`` is filled with a nullable
  ``NA`` to honor the column contract — volume is *not* fabricated. VWAP is
  therefore not computable from this source (the VWAP indicator raises a clear
  error rather than emit garbage).
- A request without ``startDate`` returns ``[]`` over a weekend (market
  closed), so an explicit ``startDate`` is always computed.
"""

from __future__ import annotations

import math
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import requests

from copilot.config import load_token

# Column contract shared with the rest of the system.
OHLC_COLUMNS = ["time", "open", "high", "low", "close", "tick_volume"]

BASE_URL = "https://api.tiingo.com/tiingo/fx"

# Internal timeframe code -> (minutes per candle, Tiingo resampleFreq).
_TIMEFRAMES: dict[str, tuple[int, str]] = {
    "M1": (1, "1min"),
    "M5": (5, "5min"),
    "M15": (15, "15min"),
    "M30": (30, "30min"),
    "H1": (60, "1hour"),
    "H4": (240, "4hour"),
    "D": (1440, "1day"),
    "D1": (1440, "1day"),
}

# --- Rate limiting + tiny cache (free tier has hourly/daily caps) ----------- #
# Minimum seconds between outbound requests (simple client-side throttle).
_MIN_REQUEST_INTERVAL_SEC = 1.0
# In-memory cache TTL: repeated calls within one candle period reuse the last
# result instead of re-hitting the API.
_CACHE_TTL_SEC = 55.0

_last_request_ts = 0.0
_cache: dict[tuple[str, str, int], tuple[float, pd.DataFrame]] = {}

# HTTP request timeout (connect, read) in seconds.
_HTTP_TIMEOUT = 15.0


class TiingoError(RuntimeError):
    """Raised when a Tiingo request fails or returns unusable data."""


class TiingoRateLimitError(TiingoError):
    """Raised specifically on an HTTP 429 (rate limit exceeded)."""


def clear_cache() -> None:
    """Clear the in-memory OHLC cache (used by tests and manual refreshes)."""
    _cache.clear()


def normalize_symbol(symbol: str) -> str:
    """Normalize a symbol to Tiingo's lowercase, separator-free form.

    ``EURUSD`` / ``EUR_USD`` / ``eur/usd`` / ``eurusd`` all resolve to
    ``eurusd``.

    Args:
        symbol: Symbol in any common form.

    Returns:
        The Tiingo ticker (lowercase, no separators).
    """
    result = symbol.strip().lower()
    for separator in ("_", "/", "-", " "):
        result = result.replace(separator, "")
    if not result:
        raise ValueError(f"Empty symbol after normalization: {symbol!r}")
    return result


def _resolve_timeframe(timeframe: str) -> tuple[int, str]:
    """Return ``(minutes, resampleFreq)`` for a timeframe code.

    Raises:
        ValueError: If the timeframe is not recognized.
    """
    key = timeframe.upper()
    spec = _TIMEFRAMES.get(key)
    if spec is None:
        supported = ", ".join(sorted(_TIMEFRAMES))
        raise ValueError(
            f"Unsupported timeframe {timeframe!r}. Supported: {supported}"
        )
    return spec


def timeframe_minutes(timeframe: str) -> int:
    """Return the number of minutes in one candle of ``timeframe``."""
    return _resolve_timeframe(timeframe)[0]


def _start_date_for(count: int, tf_minutes: int) -> str:
    """Compute a generously padded ``startDate`` (``YYYY-MM-DD``, UTC).

    Works backwards from now: estimate the calendar span for ``count`` candles
    at this timeframe, inflate for the ~2 non-trading weekend days per week,
    then pad for holidays. We over-fetch and trim later — never under-fetch.
    """
    total_minutes = count * tf_minutes
    raw_days = total_minutes / (24 * 60)
    # FX trades ~5 of every 7 calendar days; inflate to cover weekends.
    calendar_days = raw_days * (7.0 / 5.0)
    padded = int(math.ceil(calendar_days)) + 5  # holiday/edge buffer
    padded = max(padded, 4)  # floor so tiny counts still clear a weekend
    start = datetime.now(timezone.utc).date() - timedelta(days=padded)
    return start.isoformat()


def _throttle() -> None:
    """Sleep just enough to respect the client-side request interval."""
    global _last_request_ts
    if _MIN_REQUEST_INTERVAL_SEC > 0:
        elapsed = time.monotonic() - _last_request_ts
        wait = _MIN_REQUEST_INTERVAL_SEC - elapsed
        if wait > 0:
            time.sleep(wait)
    _last_request_ts = time.monotonic()


def _resolve_token(token: str | None) -> str:
    """Return a usable Tiingo token or raise a clear error."""
    resolved = token if token is not None else load_token()
    if not resolved:
        raise TiingoError(
            "No Tiingo API token. Set TIINGO_API_TOKEN in your .env "
            "(sign up free at https://www.tiingo.com)."
        )
    return resolved


def _get_json(url: str, params: dict[str, Any]) -> Any:
    """GET a URL and return parsed JSON, throttled, with clear 429 handling."""
    _throttle()
    try:
        response = requests.get(url, params=params, timeout=_HTTP_TIMEOUT)
    except requests.RequestException as exc:  # network/DNS/timeout
        raise TiingoError(f"Tiingo request failed: {exc}") from exc

    if response.status_code == 429:
        raise TiingoRateLimitError(
            "Tiingo rate limit hit (HTTP 429). The free tier has hourly/daily "
            "caps — wait and retry, or reduce request frequency."
        )
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise TiingoError(
            f"Tiingo returned HTTP {response.status_code}: {response.text[:200]}"
        ) from exc
    return response.json()


def _build_ohlc(payload: Any, tf_minutes: int, count: int) -> pd.DataFrame:
    """Turn a Tiingo FX prices payload into the OHLC contract DataFrame.

    Drops the still-forming candle (any bar whose period end is in the future)
    so no lookahead reaches the rule engine, then trims to the last ``count``.
    """
    if not payload:
        raise TiingoError(
            "Tiingo returned an empty result. Likely causes: the FX market is "
            "closed (weekend/holiday) or the computed startDate is too recent. "
            "A startDate is always sent, so this usually means market-closed."
        )

    frame = pd.DataFrame(payload)
    required = {"date", "open", "high", "low", "close"}
    missing = required - set(frame.columns)
    if missing:
        raise TiingoError(f"Tiingo response missing fields: {sorted(missing)}")

    out = pd.DataFrame()
    out["time"] = pd.to_datetime(frame["date"], utc=True)
    for col in ("open", "high", "low", "close"):
        out[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")
    # Tiingo FX has no volume; honor the contract with a nullable NA column —
    # never fabricate a value.
    out["tick_volume"] = pd.array([pd.NA] * len(out), dtype="Int64")

    out = out[OHLC_COLUMNS]
    out = out.drop_duplicates(subset="time").sort_values("time")

    # Drop the forming candle: keep only bars whose period has fully elapsed.
    now_utc = pd.Timestamp.now(tz="UTC")
    period_end = out["time"] + pd.Timedelta(minutes=tf_minutes)
    out = out[period_end <= now_utc]

    if out.empty:
        raise TiingoError(
            "No closed candles after dropping the forming bar — the requested "
            "window may be entirely in the current (incomplete) period."
        )

    return out.tail(count).reset_index(drop=True)


def get_ohlc(symbol: str, timeframe: str, count: int) -> pd.DataFrame:
    """Return the last ``count`` closed candles for ``symbol``.

    Args:
        symbol: Symbol in any common form (``EURUSD``/``EUR_USD``/``eurusd``).
        timeframe: Timeframe code, e.g. ``"M5"``, ``"H4"``, ``"D"``.
        count: Number of closed candles to return (positive).

    Returns:
        DataFrame with columns ``[time, open, high, low, close, tick_volume]``,
        ``time`` tz-aware UTC, oldest first. ``tick_volume`` is all-NA (FX
        volume is unavailable from Tiingo).

    Raises:
        ValueError: If ``count`` is not positive or the timeframe is unknown.
        TiingoError: On an empty response, HTTP error, or missing token.
        TiingoRateLimitError: On HTTP 429.
    """
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")

    tf_minutes, freq = _resolve_timeframe(timeframe)
    ticker = normalize_symbol(symbol)
    key = (ticker, timeframe.upper(), count)

    cached = _cache.get(key)
    if cached is not None and (time.monotonic() - cached[0]) < _CACHE_TTL_SEC:
        return cached[1].copy()

    params = {
        "resampleFreq": freq,
        "startDate": _start_date_for(count, tf_minutes),
        "token": _resolve_token(None),
    }
    payload = _get_json(f"{BASE_URL}/{ticker}/prices", params)
    frame = _build_ohlc(payload, tf_minutes, count)

    _cache[key] = (time.monotonic(), frame)
    return frame.copy()


def get_last_tick(symbol: str) -> dict[str, Any]:
    """Return the latest quote for ``symbol``.

    Uses Tiingo's FX top-of-book endpoint (``/tiingo/fx/top``). If that is
    unavailable (e.g. not on the free tier) it **degrades** to the latest close
    from :func:`get_ohlc`, with ``bid == ask == close`` and ``degraded: True``
    set so callers can tell it is not a real quote.

    Args:
        symbol: Symbol in any common form.

    Returns:
        ``{"bid": float, "ask": float, "time": datetime, ...}`` with UTC time.

    Raises:
        TiingoRateLimitError: On HTTP 429 (surfaced, never silently degraded).
    """
    ticker = normalize_symbol(symbol)
    params = {"tickers": ticker, "token": _resolve_token(None)}

    try:
        payload = _get_json(f"{BASE_URL}/top", params)
        if payload:
            row = payload[0]
            bid = row.get("bidPrice")
            ask = row.get("askPrice")
            raw_time = row.get("quoteTimestamp") or row.get("timestamp")
            if bid is not None and ask is not None and raw_time is not None:
                return {
                    "bid": float(bid),
                    "ask": float(ask),
                    "time": pd.to_datetime(raw_time, utc=True).to_pydatetime(),
                    "degraded": False,
                }
    except TiingoRateLimitError:
        raise  # 429 must surface, not degrade
    except TiingoError:
        pass  # fall through to the OHLC-close fallback

    # Degraded fallback: latest closed candle's close as a synthetic quote.
    frame = get_ohlc(symbol, "M1", 1)
    last = frame.iloc[-1]
    close = float(last["close"])
    return {
        "bid": close,
        "ask": close,
        "time": last["time"].to_pydatetime(),
        "degraded": True,
    }
