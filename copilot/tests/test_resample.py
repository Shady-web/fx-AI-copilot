"""Tests for local OHLC resampling (synthetic data, no network)."""

from __future__ import annotations

import pandas as pd
import pytest

from copilot.data.resample import resample_ohlc


def _m5(start: str, ohlc: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    """Build a contiguous M5 OHLC frame from (open, high, low, close) tuples."""
    times = pd.date_range(start=start, periods=len(ohlc), freq="5min", tz="UTC")
    return pd.DataFrame(
        {
            "time": times,
            "open": [o for o, _, _, _ in ohlc],
            "high": [h for _, h, _, _ in ohlc],
            "low": [low for _, _, low, _ in ohlc],
            "close": [c for _, _, _, c in ohlc],
            "tick_volume": pd.array([pd.NA] * len(ohlc), dtype="Int64"),
        }
    )


def test_m5_to_m15_ohlc_rules() -> None:
    """M15 buckets take open=first, high=max, low=min, close=last of 3 M5 bars."""
    df = _m5(
        "2024-01-15 09:00",
        [
            (10, 12, 9, 11),   # 09:00  bucket A
            (11, 13, 8, 12),   # 09:05  bucket A
            (12, 11, 10, 10),  # 09:10  bucket A
            (20, 22, 19, 21),  # 09:15  bucket B
            (21, 25, 18, 22),  # 09:20  bucket B
            (22, 23, 17, 24),  # 09:25  bucket B
        ],
    )
    out = resample_ohlc(df, "M15")

    assert len(out) == 2
    a, b = out.iloc[0], out.iloc[1]
    assert a["time"] == pd.Timestamp("2024-01-15 09:00", tz="UTC")
    assert (a["open"], a["high"], a["low"], a["close"]) == (10, 13, 8, 10)
    assert b["time"] == pd.Timestamp("2024-01-15 09:15", tz="UTC")
    assert (b["open"], b["high"], b["low"], b["close"]) == (20, 25, 17, 24)


def test_m5_to_m15_volume_stays_na() -> None:
    """Volume is NA-preserving: all-NA source aggregates to NA, never 0."""
    df = _m5("2024-01-15 09:00", [(1, 2, 0, 1)] * 3)
    out = resample_ohlc(df, "M15")
    assert out["tick_volume"].isna().all()
    assert str(out["tick_volume"].dtype) == "Int64"


def test_partial_trailing_bucket_dropped() -> None:
    """An incomplete trailing bucket (fewer than 3 M5 bars) is dropped."""
    # 4 candles: bucket A (09:00-09:15) full with 3; bucket B has only 09:15.
    df = _m5(
        "2024-01-15 09:00",
        [(10, 12, 9, 11), (11, 13, 8, 12), (12, 14, 10, 13), (20, 22, 19, 21)],
    )
    out = resample_ohlc(df, "M15")
    assert len(out) == 1
    assert out.iloc[0]["time"] == pd.Timestamp("2024-01-15 09:00", tz="UTC")


def test_m5_to_h4_full_bucket() -> None:
    """48 contiguous M5 bars aggregate into one complete H4 candle."""
    ohlc = [(100 + i, 100 + i + 1, 100 + i - 1, 100 + i) for i in range(48)]
    df = _m5("2024-01-15 08:00", ohlc)  # 08:00..11:55 -> H4 bucket [08:00,12:00)
    out = resample_ohlc(df, "H4")

    assert len(out) == 1
    row = out.iloc[0]
    assert row["time"] == pd.Timestamp("2024-01-15 08:00", tz="UTC")
    assert row["open"] == 100
    assert row["close"] == 147
    assert row["high"] == 148  # max high = (100+47)+1
    assert row["low"] == 99    # min low = (100+0)-1


def test_h4_partial_trailing_dropped() -> None:
    """A partial H4 bucket after a full one is dropped (no lookahead)."""
    ohlc = [(100 + i, 100 + i + 1, 100 + i - 1, 100 + i) for i in range(48)]
    df = _m5("2024-01-15 08:00", ohlc)
    # Append one bar into the next H4 bucket (12:00) — only 1 of 48 -> dropped.
    extra = _m5("2024-01-15 12:00", [(200, 201, 199, 200)])
    combined = pd.concat([df, extra], ignore_index=True)

    out = resample_ohlc(combined, "H4")
    assert len(out) == 1
    assert out.iloc[0]["time"] == pd.Timestamp("2024-01-15 08:00", tz="UTC")


def test_finer_target_raises() -> None:
    """Resampling to a finer timeframe than the source is rejected."""
    df = _m5("2024-01-15 09:00", [(1, 2, 0, 1)] * 3)
    with pytest.raises(ValueError, match="finer"):
        resample_ohlc(df, "M1")


def test_empty_frame_returns_copy() -> None:
    """An empty frame resamples to an empty copy without error."""
    df = _m5("2024-01-15 09:00", [(1, 2, 0, 1)]).iloc[0:0]
    out = resample_ohlc(df, "M15")
    assert out.empty
    assert list(out.columns) == list(df.columns)
