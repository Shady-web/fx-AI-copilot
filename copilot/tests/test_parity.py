"""Tests for the parity comparison logic (M2.5).

These exercise the pure comparison in ``tools.parity_check`` with tiny
synthetic fixtures — no live MT5 terminal required. They confirm the checker
PASSES on matching values and FAILS on a deliberately mismatched indicator,
flagging the right one.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from copilot.tools import parity_check as pc


def _indexed(times: list[str], **columns: list[float]) -> pd.DataFrame:
    """Build a time-indexed frame of indicator columns."""
    idx = pd.to_datetime(times, utc=True)
    return pd.DataFrame(columns, index=pd.Index(idx, name="time"))


TIMES = [
    "2024-01-15T09:00:00Z",
    "2024-01-15T09:05:00Z",
    "2024-01-15T09:10:00Z",
    "2024-01-15T09:15:00Z",
    "2024-01-15T09:20:00Z",
]

TOL = {"ema_14": 1e-4, "rsi_14": 0.5}


def test_compare_passes_on_matching_values() -> None:
    """Identical computed/reference values pass for every indicator."""
    ref = _indexed(
        TIMES,
        ema_14=[1.1000, 1.1002, 1.1004, 1.1006, 1.1008],
        rsi_14=[50.0, 52.0, 54.0, 56.0, 58.0],
    )
    computed = ref.copy()
    warmups = {"ema_14": 0, "rsi_14": 0}

    results = {r.column: r for r in pc.compare(computed, ref, TOL, warmups)}

    assert results["ema_14"].passed
    assert results["rsi_14"].passed
    assert results["ema_14"].max_abs == pytest.approx(0.0)
    assert results["rsi_14"].n_compared == 5


def test_compare_flags_the_mismatched_indicator() -> None:
    """A divergence beyond tolerance fails only the offending indicator."""
    ref = _indexed(
        TIMES,
        ema_14=[1.1000, 1.1002, 1.1004, 1.1006, 1.1008],
        rsi_14=[50.0, 52.0, 54.0, 56.0, 58.0],
    )
    computed = ref.copy()
    # Break RSI on the 4th candle by 3 points (>> 0.5 tolerance); EMA untouched.
    computed.loc[pd.Timestamp("2024-01-15T09:15:00Z"), "rsi_14"] = 59.0
    warmups = {"ema_14": 0, "rsi_14": 0}

    results = {r.column: r for r in pc.compare(computed, ref, TOL, warmups)}

    assert results["ema_14"].passed
    assert not results["rsi_14"].passed
    assert results["rsi_14"].max_abs == pytest.approx(3.0)
    assert results["rsi_14"].worst_time == pd.Timestamp("2024-01-15T09:15:00Z")


def test_compare_ignores_warmup_candles() -> None:
    """A mismatch confined to the warmup window is not penalized."""
    ref = _indexed(
        TIMES,
        rsi_14=[50.0, 52.0, 54.0, 56.0, 58.0],
    )
    computed = ref.copy()
    # Large error on the first two candles only — inside a warmup of 2.
    computed.iloc[0, 0] = 99.0
    computed.iloc[1, 0] = 99.0
    warmups = {"rsi_14": 2}

    results = {r.column: r for r in pc.compare(computed, ref, TOL, warmups)}

    assert results["rsi_14"].passed
    assert results["rsi_14"].n_compared == 3  # first two skipped


def test_compare_missing_computed_column_fails() -> None:
    """A reference column absent from the computed frame is a failure."""
    ref = _indexed(TIMES, ema_14=[1.1] * 5)
    computed = _indexed(TIMES, something_else=[0.0] * 5)
    warmups = {"ema_14": 0}

    results = {r.column: r for r in pc.compare(computed, ref, TOL, warmups)}

    assert not results["ema_14"].passed
    assert results["ema_14"].n_compared == 0


def test_tolerance_for_known_and_unknown() -> None:
    """Tolerance lookup uses the table, with a default fallback."""
    assert pc.tolerance_for("rsi") == pc.TOLERANCES["rsi"]
    assert pc.tolerance_for("EMA") == pc.TOLERANCES["ema"]  # case-insensitive
    assert pc.tolerance_for("nonesuch") == pc.DEFAULT_TOLERANCE


def test_spec_column_defaults_match_engine() -> None:
    """The parity column resolver mirrors the engine's default naming."""
    assert pc._spec_column({"name": "rsi", "params": {"length": 14}}) == "rsi_14"
    assert pc._spec_column({"name": "vwap"}) == "vwap"
    assert (
        pc._spec_column({"name": "macd", "params": {"fast": 12, "slow": 26, "signal": 9}})
        == "macd_12_26_9"
    )
    assert pc._spec_column({"name": "ema", "column": "custom"}) == "custom"


def test_build_scaffold_blank_fields_and_correct_columns() -> None:
    """Scaffold emits real timestamps + column names with blank reference fields.

    A blank reference field must round-trip through load_fixture as NaN so an
    unfilled scaffold is reported as needing values (never a false pass).
    """
    from copilot.indicators import engine

    times = pd.date_range("2024-01-15 09:00", periods=20, freq="5min", tz="UTC")
    close = pd.Series([1.10 + i * 1e-4 for i in range(20)])
    df = pd.DataFrame(
        {
            "time": times,
            "open": close,
            "high": close + 1e-4,
            "low": close - 1e-4,
            "close": close,
            "tick_volume": range(100, 120),
        }
    )
    specs = [
        {"name": "ema", "params": {"length": 14}},
        {"name": "rsi", "params": {"length": 14}},
    ]
    computed = engine.compute(df, specs)

    text = pc.build_scaffold("EURUSD", "M5", specs, computed, n_rows=3)

    # Column names and a copilot guide comment are present.
    assert "ema_14:" in text
    assert "rsi_14:" in text
    assert "# copilot:" in text

    # Round-trips: 3 candles, blank reference values -> NaN, comparison reports
    # them as unfilled (n_compared == 0) rather than passing.
    parsed = pc.load_fixture(_write_tmp(text))
    assert len(parsed.reference) == 3
    warmups = {c: 0 for c in parsed.reference.columns}
    tols = {c: 1.0 for c in parsed.reference.columns}
    results = pc.compare(computed.set_index("time"), parsed.reference, tols, warmups)
    for r in results:
        assert r.n_compared == 0
        assert not r.passed


def _write_tmp(text: str) -> Path:
    """Write text to a temp file and return its path (test helper)."""
    import tempfile

    fd = tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    )
    fd.write(text)
    fd.close()
    return Path(fd.name)


def test_load_example_fixture() -> None:
    """The shipped example fixture parses into a usable Fixture."""
    fixture_path = (
        Path(__file__).resolve().parent.parent
        / "tools"
        / "parity_fixtures"
        / "EURUSD_M5.yaml"
    )
    fixture = pc.load_fixture(fixture_path)

    assert fixture.symbol == "EURUSD"
    assert fixture.timeframe == "M5"
    assert len(fixture.specs) == 5
    assert "ema_14" in fixture.reference.columns
    assert str(fixture.reference.index.tz) == "UTC"
    assert fixture.reference.index.is_monotonic_increasing
