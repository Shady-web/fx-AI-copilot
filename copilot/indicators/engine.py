"""Config-driven indicator engine (M2).

Given an OHLC DataFrame (from the M1 data layer) and a list of indicator
*specs*, compute the requested indicators and append them as new columns.
Nothing is hardcoded to a particular trader setup — the trader's real
indicator choices arrive later as config and flow straight through here.

Spec shape::

    {"name": "rsi", "params": {"length": 14}, "column": "rsi_14"}

- ``name``    – indicator id (case-insensitive), looked up in the registry.
- ``params``  – indicator parameters (optional; sensible defaults applied).
- ``column``  – output column name (optional; a default is derived). For
                multi-output indicators (e.g. MACD) it acts as the base name.

Backend note
------------
Indicators are implemented directly on top of pandas/numpy using standard
formulas (Wilder's RSI/ATR, canonical EMA/MACD, session-anchored VWAP). This
keeps results deterministic and dependency-light. Adding an indicator is a
single ``@register`` entry — the dispatch is a registry dict, never a chain of
``if/else``. A different backend (e.g. pandas-ta) could be dropped in per
indicator without changing ``compute``.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

# An indicator computes from the OHLC frame + params, optionally honoring a
# caller-supplied base name, and returns one or more (column_name, series)
# pairs. Returning pairs (not a bare Series) lets a single indicator emit
# several columns, e.g. MACD -> line/signal/histogram.
IndicatorFn = Callable[[pd.DataFrame, dict, str | None], list[tuple[str, "pd.Series"]]]

_REGISTRY: dict[str, IndicatorFn] = {}


def register(name: str) -> Callable[[IndicatorFn], IndicatorFn]:
    """Register an indicator implementation under ``name`` (case-insensitive)."""

    def decorator(fn: IndicatorFn) -> IndicatorFn:
        _REGISTRY[name.lower()] = fn
        return fn

    return decorator


def supported_indicators() -> list[str]:
    """Return the sorted list of registered indicator names."""
    return sorted(_REGISTRY)


def compute(df: pd.DataFrame, specs: list[dict]) -> pd.DataFrame:
    """Compute indicators from ``specs`` and append them to a copy of ``df``.

    Args:
        df: OHLC DataFrame with at least the columns an indicator needs
            (``close`` for RSI/EMA/SMA/MACD; ``high``/``low``/``close`` for
            ATR; ``high``/``low``/``close``/``tick_volume``/``time`` for VWAP).
        specs: List of indicator specs (see module docstring). An empty list
            returns an unchanged copy of ``df``.

    Returns:
        A new DataFrame — the input plus one or more indicator columns. The
        input is never mutated in place.

    Raises:
        ValueError: If an indicator name is unknown, if two specs would write
            the same output column (or collide with an existing column), or if
            a required OHLC column is missing.

    Notes:
        When there are fewer candles than an indicator's lookback (e.g. RSI
        length 14 on 10 rows), the leading rows are ``NaN`` rather than an
        error.
    """
    result = df.copy()
    if not specs:
        return result

    existing = set(result.columns)
    planned: list[tuple[str, pd.Series]] = []
    produced: set[str] = set()

    for spec in specs:
        name = str(spec.get("name", "")).lower()
        fn = _REGISTRY.get(name)
        if fn is None:
            raise ValueError(
                f"Unknown indicator {spec.get('name')!r}. "
                f"Supported: {', '.join(supported_indicators())}"
            )

        params = spec.get("params") or {}
        base = spec.get("column")
        outputs = fn(result, params, base)

        for column, series in outputs:
            if column in produced or column in existing:
                raise ValueError(
                    f"Duplicate output column {column!r} — each indicator "
                    "spec must produce unique column names. Set a distinct "
                    "'column' in the spec."
                )
            produced.add(column)
            planned.append((column, series))

    for column, series in planned:
        # Align on the frame's index so appended columns line up row-for-row.
        result[column] = np.asarray(series)

    return result


# --------------------------------------------------------------------------- #
# Shared math helpers
# --------------------------------------------------------------------------- #


def _require(df: pd.DataFrame, columns: list[str], indicator: str) -> None:
    """Raise a clear error if ``df`` is missing columns an indicator needs."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"{indicator} requires column(s) {missing}, "
            f"present columns: {list(df.columns)}"
        )


def _ema(series: pd.Series, length: int) -> pd.Series:
    """Exponential moving average (adjust=False), NaN until ``length`` rows.

    Uses the canonical smoothing factor ``alpha = 2 / (length + 1)`` with the
    recursion seeded at the first value; ``min_periods=length`` masks the
    warmup so callers see leading NaNs when the lookback is not yet satisfied.
    """
    return series.ewm(span=length, adjust=False, min_periods=length).mean()


def _wilder(series: pd.Series, length: int) -> pd.Series:
    """Wilder's smoothing (RMA): EWMA with ``alpha = 1 / length``."""
    return series.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


# --------------------------------------------------------------------------- #
# Indicators — each is one registry entry.
# --------------------------------------------------------------------------- #


@register("rsi")
def _rsi(
    df: pd.DataFrame, params: dict, base: str | None
) -> list[tuple[str, pd.Series]]:
    """Relative Strength Index (Wilder). Params: ``length`` (default 14)."""
    length = int(params.get("length", 14))
    _require(df, ["close"], "RSI")

    delta = df["close"].diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = _wilder(gain, length)
    avg_loss = _wilder(loss, length)

    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When average loss is zero (pure up-moves), RSI is 100 by definition;
    # guard the divide-by-zero that would otherwise yield inf-driven values.
    rsi = rsi.where(avg_loss != 0, 100.0)
    # Preserve the warmup mask (both averages NaN during warmup).
    rsi = rsi.where(avg_gain.notna() & avg_loss.notna())

    name = base or f"rsi_{length}"
    return [(name, rsi)]


@register("ema")
def _ema_indicator(
    df: pd.DataFrame, params: dict, base: str | None
) -> list[tuple[str, pd.Series]]:
    """Exponential moving average. Params: ``length`` (default 20)."""
    length = int(params.get("length", 20))
    _require(df, ["close"], "EMA")
    name = base or f"ema_{length}"
    return [(name, _ema(df["close"], length))]


@register("sma")
def _sma_indicator(
    df: pd.DataFrame, params: dict, base: str | None
) -> list[tuple[str, pd.Series]]:
    """Simple moving average. Params: ``length`` (default 20)."""
    length = int(params.get("length", 20))
    _require(df, ["close"], "SMA")
    name = base or f"sma_{length}"
    return [(name, df["close"].rolling(length).mean())]


@register("macd")
def _macd(
    df: pd.DataFrame, params: dict, base: str | None
) -> list[tuple[str, pd.Series]]:
    """MACD. Params: ``fast`` (12), ``slow`` (26), ``signal`` (9).

    Emits three columns: the MACD line (``base``), the signal line
    (``base_signal``), and the histogram (``base_hist``).
    """
    fast = int(params.get("fast", 12))
    slow = int(params.get("slow", 26))
    signal = int(params.get("signal", 9))
    _require(df, ["close"], "MACD")

    macd_line = _ema(df["close"], fast) - _ema(df["close"], slow)
    signal_line = _ema(macd_line, signal)
    histogram = macd_line - signal_line

    name = base or f"macd_{fast}_{slow}_{signal}"
    return [
        (name, macd_line),
        (f"{name}_signal", signal_line),
        (f"{name}_hist", histogram),
    ]


@register("atr")
def _atr(
    df: pd.DataFrame, params: dict, base: str | None
) -> list[tuple[str, pd.Series]]:
    """Average True Range (Wilder). Params: ``length`` (default 14)."""
    length = int(params.get("length", 14))
    _require(df, ["high", "low", "close"], "ATR")

    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    name = base or f"atr_{length}"
    return [(name, _wilder(true_range, length))]


@register("vwap")
def _vwap(
    df: pd.DataFrame, params: dict, base: str | None
) -> list[tuple[str, pd.Series]]:
    """Session-anchored VWAP.

    **Anchoring:** the session resets at the start of each trading day. The
    forex convention is the broker/session 00:00, which is often **not** UTC —
    so ``session_offset_hours`` shifts the UTC candle time to session-local
    time before flooring to the day. Example: a session on UTC+2 uses
    ``session_offset_hours: 2`` so that 22:00 UTC (00:00 local) starts a new
    session. The default of ``0`` anchors to the UTC calendar day.

    Within a session VWAP is the running sum of ``typical_price *
    tick_volume`` over the running sum of ``tick_volume``, where
    ``typical_price = (high + low + close) / 3``.

    **Volume requirement:** VWAP needs real volume. If ``tick_volume`` is
    missing or entirely null — as on the Tiingo FX feed, which provides no
    volume — this raises a clear ``ValueError`` rather than returning NaN
    silently or substituting a volume proxy. Disable VWAP in config on such a
    feed, or supply a volume-bearing data source.

    Params:
        session_offset_hours: Broker UTC offset in hours (int/float, default
            0). Set this to the source's session offset so the daily anchor
            matches the trader's chart.
    """
    _require(df, ["high", "low", "close", "time"], "VWAP")

    volume_missing = "tick_volume" not in df.columns
    volume = None if volume_missing else df["tick_volume"]
    if volume_missing or (len(df) > 0 and volume.isna().all()):
        raise ValueError(
            "VWAP requires a volume-bearing data source, but 'tick_volume' is "
            "missing or entirely null on the current feed (e.g. Tiingo FX "
            "provides no volume). VWAP is unavailable here — disable it in "
            "config or use a data source that includes volume."
        )

    offset_hours = float(params.get("session_offset_hours", 0))
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    broker_time = pd.to_datetime(df["time"], utc=True) + pd.Timedelta(
        hours=offset_hours
    )
    session = broker_time.dt.floor("D")

    cum_pv = (typical * volume).groupby(session).cumsum()
    cum_vol = volume.groupby(session).cumsum()
    vwap = cum_pv / cum_vol

    name = base or "vwap"
    return [(name, vwap)]
