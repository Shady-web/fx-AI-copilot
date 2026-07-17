"""MetaTrader5 data layer: connect, fetch OHLC, fetch ticks.

Poll-based only — there are no WebSockets. Callers pull the last N closed
candles or the latest tick on demand (e.g. the monitor loop wakes on each
candle close and pulls fresh data).

The ``MetaTrader5`` package is Windows-only, so the import is guarded: the
module imports cleanly on any platform, and tests inject a mock in place of
the real terminal binding.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

import pandas as pd

try:  # pragma: no cover - import guard is environment dependent
    import MetaTrader5 as mt5
except ImportError:  # pragma: no cover
    mt5 = None  # type: ignore[assignment]

from copilot.config import MT5Credentials, load_credentials

# Columns returned by :func:`get_ohlc`, in order.
OHLC_COLUMNS = ["time", "open", "high", "low", "close", "tick_volume"]

# Map human timeframe strings to the ``MetaTrader5`` constant *names*. The
# constants are resolved from the live module at call time (via ``getattr``),
# so this table stays valid whether ``mt5`` is the real package or a test mock.
_TIMEFRAME_NAMES: dict[str, str] = {
    "M1": "TIMEFRAME_M1",
    "M2": "TIMEFRAME_M2",
    "M3": "TIMEFRAME_M3",
    "M4": "TIMEFRAME_M4",
    "M5": "TIMEFRAME_M5",
    "M6": "TIMEFRAME_M6",
    "M10": "TIMEFRAME_M10",
    "M12": "TIMEFRAME_M12",
    "M15": "TIMEFRAME_M15",
    "M20": "TIMEFRAME_M20",
    "M30": "TIMEFRAME_M30",
    "H1": "TIMEFRAME_H1",
    "H2": "TIMEFRAME_H2",
    "H3": "TIMEFRAME_H3",
    "H4": "TIMEFRAME_H4",
    "H6": "TIMEFRAME_H6",
    "H8": "TIMEFRAME_H8",
    "H12": "TIMEFRAME_H12",
    "D1": "TIMEFRAME_D1",
    "W1": "TIMEFRAME_W1",
    "MN1": "TIMEFRAME_MN1",
}

# Tracks whether the terminal has been initialized so ``connect`` is idempotent.
_initialized = False


class MT5Error(RuntimeError):
    """Raised when an MT5 terminal operation fails."""


def _require_mt5() -> Any:
    """Return the bound MT5 module or raise if it is unavailable."""
    if mt5 is None:
        raise MT5Error(
            "The MetaTrader5 package is not available in this environment. "
            "It is Windows-only; install it on a machine running the terminal."
        )
    return mt5


def _resolve_timeframe(timeframe: str) -> Any:
    """Translate a timeframe string (e.g. ``\"M5\"``) to its MT5 constant.

    Args:
        timeframe: Case-insensitive timeframe code such as ``\"M5\"`` or ``\"H4\"``.

    Returns:
        The corresponding ``MetaTrader5`` timeframe constant.

    Raises:
        ValueError: If the timeframe string is not recognized.
    """
    module = _require_mt5()
    key = timeframe.upper()
    name = _TIMEFRAME_NAMES.get(key)
    if name is None:
        supported = ", ".join(sorted(_TIMEFRAME_NAMES))
        raise ValueError(
            f"Unsupported timeframe {timeframe!r}. Supported: {supported}"
        )
    return getattr(module, name)


def connect(credentials: MT5Credentials | None = None) -> bool:
    """Initialize the MT5 terminal using credentials from the environment.

    Idempotent: calling it again while already connected is a no-op that
    returns ``True`` without re-initializing.

    Args:
        credentials: Optional explicit credentials. When omitted they are
            loaded from the environment / ``.env``.

    Returns:
        ``True`` once the terminal is initialized.

    Raises:
        MT5Error: If credentials are incomplete or initialization fails.
    """
    global _initialized
    module = _require_mt5()
    if _initialized:
        return True

    creds = credentials if credentials is not None else load_credentials()
    if not creds.is_complete():
        raise MT5Error(
            "Incomplete MT5 credentials. Set MT5_LOGIN, MT5_PASSWORD, "
            "MT5_SERVER and MT5_PATH in your .env file."
        )

    ok = module.initialize(
        path=creds.path,
        login=creds.login,
        password=creds.password,
        server=creds.server,
    )
    if not ok:
        raise MT5Error(f"MT5 initialize() failed: {module.last_error()}")

    _initialized = True
    return True


def shutdown() -> None:
    """Cleanly disconnect from the MT5 terminal (safe to call when idle)."""
    global _initialized
    if mt5 is not None and _initialized:
        mt5.shutdown()
    _initialized = False


@contextmanager
def session(credentials: MT5Credentials | None = None) -> Iterator[None]:
    """Context manager that connects on entry and shuts down on exit.

    Ensures the terminal is not left initialized after a call chain::

        with session():
            df = get_ohlc("EURUSD", "M5", 500)
    """
    connect(credentials)
    try:
        yield
    finally:
        shutdown()


def get_ohlc(symbol: str, timeframe: str, count: int) -> pd.DataFrame:
    """Return the last ``count`` **closed** candles for ``symbol``.

    The currently forming candle is excluded (we read from position 1, not 0),
    so every returned row is a completed bar.

    Args:
        symbol: Instrument symbol, e.g. ``\"EURUSD\"``.
        timeframe: Timeframe code, e.g. ``\"M5\"`` or ``\"H4\"``.
        count: Number of closed candles to return. Must be positive.

    Returns:
        A DataFrame with columns ``[time, open, high, low, close,
        tick_volume]``, ``time`` as timezone-aware UTC datetimes, ordered
        oldest first (newest row last).

    Raises:
        ValueError: If ``count`` is not positive or the timeframe is unknown.
        MT5Error: If the terminal returns no data.
    """
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")

    module = _require_mt5()
    tf = _resolve_timeframe(timeframe)
    # start_pos=1 skips the current (still-forming) candle at position 0.
    rates = module.copy_rates_from_pos(symbol, tf, 1, count)
    if rates is None or len(rates) == 0:
        raise MT5Error(
            f"No OHLC data for {symbol} {timeframe}: {module.last_error()}"
        )

    frame = pd.DataFrame(rates)
    missing = [col for col in OHLC_COLUMNS if col not in frame.columns]
    if missing:
        raise MT5Error(f"MT5 returned rates without columns: {missing}")

    frame = frame[OHLC_COLUMNS].copy()
    # MT5 timestamps are epoch seconds in UTC.
    frame["time"] = pd.to_datetime(frame["time"], unit="s", utc=True)
    frame = frame.sort_values("time").reset_index(drop=True)
    return frame


def get_last_tick(symbol: str) -> dict[str, Any]:
    """Return the latest tick for ``symbol``.

    Args:
        symbol: Instrument symbol, e.g. ``\"EURUSD\"``.

    Returns:
        A dict with at least ``bid``, ``ask`` and ``time`` (a timezone-aware
        UTC datetime). Additional raw fields (e.g. ``last``, ``volume``) are
        included when the terminal provides them.

    Raises:
        MT5Error: If no tick is available for the symbol.
    """
    module = _require_mt5()
    tick = module.symbol_info_tick(symbol)
    if tick is None:
        raise MT5Error(
            f"No tick available for {symbol}: {module.last_error()}"
        )

    # ``symbol_info_tick`` returns a named tuple; ``_asdict`` gives all fields.
    if hasattr(tick, "_asdict"):
        data = dict(tick._asdict())
    else:  # pragma: no cover - defensive for non-namedtuple mocks
        data = {
            "bid": getattr(tick, "bid", None),
            "ask": getattr(tick, "ask", None),
            "time": getattr(tick, "time", None),
        }

    raw_time = data.get("time")
    if raw_time is not None:
        data["time"] = datetime.fromtimestamp(int(raw_time), tz=timezone.utc)
    return data
