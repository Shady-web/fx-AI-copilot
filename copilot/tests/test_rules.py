"""Tests for the config-driven rule engine (M3).

All fixtures are crafted synthetic multi-timeframe DataFrames (no network), so
results are deterministic. The latest closed candle is the last row of each
frame.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from copilot.rules import (
    Condition,
    Reference,
    Setup,
    SetupConfigError,
    evaluate,
    load_setups,
    supported_operators,
)

_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "sample_setup.yaml"


def _df(n: int, **columns: list[float]) -> pd.DataFrame:
    """Build a timeframe frame with a time column plus given indicator columns."""
    data: dict[str, object] = {
        "time": pd.date_range("2024-03-01", periods=n, freq="5min", tz="UTC")
    }
    data.update(columns)
    return pd.DataFrame(data)


def _one(condition: Condition, market_state: dict[str, pd.DataFrame]) -> bool:
    """Evaluate a single-condition setup and return whether it matched."""
    setup = Setup(name="t", conditions=[condition])
    return evaluate(setup, market_state).matched


# --- comparison operators --------------------------------------------------- #


def test_comparison_operators() -> None:
    ms = {"M5": _df(1, rsi_14=[25.0])}
    assert _one(Condition("rsi_14", "M5", "<", 30), ms) is True
    assert _one(Condition("rsi_14", "M5", ">", 30), ms) is False
    assert _one(Condition("rsi_14", "M5", "<=", 25), ms) is True
    assert _one(Condition("rsi_14", "M5", ">=", 25), ms) is True
    assert _one(Condition("rsi_14", "M5", "==", 25), ms) is True
    assert _one(Condition("rsi_14", "M5", "==", 25.0000000001), ms) is True  # tol
    assert _one(Condition("rsi_14", "M5", "==", 26), ms) is False


def test_right_can_be_a_reference() -> None:
    """The right side can reference another value (possibly another timeframe)."""
    ms = {
        "M5": _df(1, close=[1.1050]),
        "H4": _df(1, ema_50=[1.1000]),
    }
    cond = Condition("close", "M5", ">", Reference("ema_50", "H4"))
    assert _one(cond, ms) is True
    cond_fail = Condition("close", "M5", "<", Reference("ema_50", "H4"))
    assert _one(cond_fail, ms) is False


# --- crosses ---------------------------------------------------------------- #


def test_crosses_above() -> None:
    # prev: 9 <= 21 ; now: 9 > 21  -> cross up
    ms = {"M5": _df(2, ema_9=[1.0990, 1.1010], ema_21=[1.1000, 1.1000])}
    cond = Condition("ema_9", "M5", "crosses_above", Reference("ema_21", "M5"))
    assert _one(cond, ms) is True

    # already above on both candles -> not a fresh cross
    ms2 = {"M5": _df(2, ema_9=[1.1005, 1.1010], ema_21=[1.1000, 1.1000])}
    assert _one(cond, ms2) is False


def test_crosses_below() -> None:
    ms = {"M5": _df(2, ema_9=[1.1010, 1.0990], ema_21=[1.1000, 1.1000])}
    cond = Condition("ema_9", "M5", "crosses_below", Reference("ema_21", "M5"))
    assert _one(cond, ms) is True

    ms2 = {"M5": _df(2, ema_9=[1.0995, 1.0990], ema_21=[1.1000, 1.1000])}
    assert _one(cond, ms2) is False


def test_crosses_against_constant() -> None:
    ms = {"M5": _df(2, rsi_14=[28.0, 32.0])}
    cond = Condition("rsi_14", "M5", "crosses_above", 30)
    assert _one(cond, ms) is True


# --- break of structure ----------------------------------------------------- #


def test_break_of_structure_high() -> None:
    # prior 3 highs = [1.1010, 1.1012, 1.1011]; current close breaks above max.
    ms = {
        "M5": _df(
            4,
            high=[1.1010, 1.1012, 1.1011, 1.1020],
            close=[1.1005, 1.1008, 1.1007, 1.1015],
        )
    }
    broken = Condition(
        "close", "M5", "break_of_structure", params={"lookback": 3, "side": "high"}
    )
    assert _one(broken, ms) is True

    # current close does NOT exceed the prior swing high.
    ms2 = {
        "M5": _df(
            4,
            high=[1.1010, 1.1012, 1.1011, 1.1013],
            close=[1.1005, 1.1008, 1.1007, 1.1009],
        )
    }
    assert _one(broken, ms2) is False


def test_break_of_structure_low() -> None:
    ms = {
        "M5": _df(
            4,
            low=[1.0990, 1.0988, 1.0989, 1.0980],
            close=[1.0995, 1.0993, 1.0994, 1.0985],
        )
    }
    broken = Condition(
        "close", "M5", "break_of_structure", params={"lookback": 3, "side": "low"}
    )
    assert _one(broken, ms) is True


# --- multi-timeframe + any_of ----------------------------------------------- #


def test_multi_timeframe_requires_both() -> None:
    setup = Setup(
        name="mtf",
        conditions=[
            Condition("rsi_14", "M5", "<", 30),
            Condition("close", "H4", ">", Reference("ema_50", "H4")),
        ],
    )
    # Both hold -> match.
    good = {"M5": _df(1, rsi_14=[25.0]), "H4": _df(1, close=[1.11], ema_50=[1.10])}
    assert evaluate(setup, good).matched is True

    # H4 fails -> no match, and the H4 condition is in `failed`.
    bad = {"M5": _df(1, rsi_14=[25.0]), "H4": _df(1, close=[1.09], ema_50=[1.10])}
    result = evaluate(setup, bad)
    assert result.matched is False
    assert any("H4" in f for f in result.failed)
    assert any("M5" in p for p in result.passed)


def test_any_of_matches_when_one_passes() -> None:
    setup = Setup(
        name="or",
        conditions=[Condition("rsi_14", "M5", "<", 30)],
        any_of=[
            Condition("ema_9", "M5", ">", 999),  # fails
            Condition("close", "M5", ">", 1.0),  # passes
        ],
    )
    ms = {"M5": _df(1, rsi_14=[25.0], ema_9=[1.10], close=[1.10])}
    assert evaluate(setup, ms).matched is True


def test_any_of_fails_when_none_pass() -> None:
    setup = Setup(
        name="or",
        conditions=[Condition("rsi_14", "M5", "<", 30)],
        any_of=[
            Condition("ema_9", "M5", ">", 999),
            Condition("close", "M5", ">", 999),
        ],
    )
    ms = {"M5": _df(1, rsi_14=[25.0], ema_9=[1.10], close=[1.10])}
    result = evaluate(setup, ms)
    assert result.matched is False
    assert any("any_of" in f for f in result.failed)


# --- edge cases ------------------------------------------------------------- #


def test_missing_column_raises() -> None:
    ms = {"M5": _df(1, close=[1.10])}
    cond = Condition("rsi_14", "M5", "<", 30)  # rsi_14 not computed
    with pytest.raises(ValueError, match="rsi_14"):
        _one(cond, ms)


def test_missing_timeframe_raises() -> None:
    ms = {"M5": _df(1, rsi_14=[25.0])}
    cond = Condition("rsi_14", "H4", "<", 30)  # no H4 data
    with pytest.raises(ValueError, match="H4"):
        _one(cond, ms)


def test_insufficient_lookback_degrades_to_false() -> None:
    """A lookback deeper than the data degrades to False (not a crash)."""
    ms = {"M5": _df(1, rsi_14=[25.0])}
    cond = Condition("rsi_14", "M5", "<", 30, lookback=5)
    setup = Setup(name="t", conditions=[cond])
    result = evaluate(setup, ms)
    assert result.matched is False
    assert any("insufficient" in f for f in result.failed)


def test_crosses_insufficient_data_degrades() -> None:
    """A cross with only one candle degrades to False, not a crash."""
    ms = {"M5": _df(1, ema_9=[1.10], ema_21=[1.10])}
    cond = Condition("ema_9", "M5", "crosses_above", Reference("ema_21", "M5"))
    setup = Setup(name="t", conditions=[cond])
    result = evaluate(setup, ms)
    assert result.matched is False
    assert any("insufficient" in f for f in result.failed)


# --- match result detail ---------------------------------------------------- #


def test_match_result_carries_detail() -> None:
    setup = Setup(name="detail", conditions=[Condition("rsi_14", "M5", "<", 30)])
    ms = {"M5": _df(1, rsi_14=[25.0])}
    result = evaluate(setup, ms)
    assert result.setup_name == "detail"
    assert result.matched is True
    assert len(result.passed) == 1 and "rsi_14" in result.passed[0]
    assert result.failed == []


def test_supported_operators_registry() -> None:
    assert set(supported_operators()) >= {
        ">", "<", ">=", "<=", "==",
        "crosses_above", "crosses_below", "break_of_structure",
    }


# --- loader ----------------------------------------------------------------- #


def test_load_sample_setup_fixture() -> None:
    setups = load_setups(_FIXTURE)
    assert len(setups) == 1
    setup = setups[0]
    assert setup.name == "rsi_oversold_pullback"
    assert setup.direction == "long"
    assert len(setup.conditions) == 2
    assert len(setup.any_of) == 2
    # The H4 condition's right side parsed into a Reference.
    h4_cond = setup.conditions[1]
    assert isinstance(h4_cond.right, Reference)
    assert h4_cond.right.column == "ema_50"


def test_sample_fixture_matches_crafted_data() -> None:
    """The sample setup matches data engineered to satisfy it."""
    setup = load_setups(_FIXTURE)[0]
    ms = {
        # M5: RSI oversold; ema_9 crosses above ema_21 (any_of trigger #1).
        "M5": _df(
            2,
            rsi_14=[40.0, 25.0],
            ema_9=[1.0990, 1.1010],
            ema_21=[1.1000, 1.1000],
            close=[1.1000, 1.1010],
            high=[1.1005, 1.1015],
        ),
        # H4: close above ema_50 (uptrend).
        "H4": _df(1, close=[1.1100], ema_50=[1.1000]),
    }
    assert evaluate(setup, ms).matched is True


def test_sample_fixture_no_match_when_rsi_not_oversold() -> None:
    setup = load_setups(_FIXTURE)[0]
    ms = {
        "M5": _df(
            2,
            rsi_14=[50.0, 55.0],  # not oversold -> AND condition fails
            ema_9=[1.0990, 1.1010],
            ema_21=[1.1000, 1.1000],
            close=[1.1000, 1.1010],
            high=[1.1005, 1.1015],
        ),
        "H4": _df(1, close=[1.1100], ema_50=[1.1000]),
    }
    result = evaluate(setup, ms)
    assert result.matched is False
    assert any("rsi_14" in f for f in result.failed)


def test_empty_conditions_raises_at_load() -> None:
    with pytest.raises(SetupConfigError, match="non-empty"):
        from copilot.rules import parse_setups

        parse_setups({"setups": [{"name": "x", "conditions": []}]})


def test_unknown_operator_raises_at_load() -> None:
    from copilot.rules import parse_setups

    with pytest.raises(SetupConfigError, match="unknown operator"):
        parse_setups(
            {"setups": [{"name": "x", "conditions": [
                {"left": "rsi_14", "timeframe": "M5", "operator": "≈", "right": 30}
            ]}]}
        )


def test_duplicate_setup_names_raise() -> None:
    from copilot.rules import parse_setups

    spec = {"left": "rsi_14", "timeframe": "M5", "operator": "<", "right": 30}
    with pytest.raises(SetupConfigError, match="Duplicate"):
        parse_setups(
            {"setups": [
                {"name": "dup", "conditions": [spec]},
                {"name": "dup", "conditions": [spec]},
            ]}
        )
