"""Config-driven rule engine (M3).

Evaluate a :class:`~copilot.rules.schema.Setup` against per-timeframe indicator
DataFrames (from M2) and report a :class:`MatchResult` with per-condition
pass/fail detail (which later feeds alert explanations).

Operators live in a small registry — adding one is a single ``@operator("name")``
entry, not edits scattered through ``evaluate``. Evaluation always uses the
**latest closed candle** on each timeframe (the M1 layer already drops the
forming candle), so there is no lookahead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from copilot.rules.schema import Condition, Reference, Setup

# Absolute tolerance for float equality / cross detection.
_FLOAT_TOL = 1e-9

# An operator takes the resolved evaluation context and returns
# (passed, human-readable detail).
OperatorFn = Callable[["_Context"], "tuple[bool, str]"]

_OPERATORS: dict[str, OperatorFn] = {}


def operator(name: str) -> Callable[[OperatorFn], OperatorFn]:
    """Register an operator implementation under ``name``."""

    def decorator(fn: OperatorFn) -> OperatorFn:
        _OPERATORS[name] = fn
        return fn

    return decorator


def supported_operators() -> list[str]:
    """Return the sorted list of registered operator names."""
    return sorted(_OPERATORS)


@dataclass
class MatchResult:
    """Outcome of evaluating a setup.

    Attributes:
        setup_name: The setup that was evaluated.
        matched: ``True`` when all AND-conditions pass and (if present) at least
            one ``any_of`` condition passes.
        passed: Human-readable descriptions of conditions that passed.
        failed: Human-readable descriptions of conditions that failed.
    """

    setup_name: str
    matched: bool
    passed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


@dataclass
class _Context:
    """Everything an operator needs to evaluate one condition."""

    market_state: dict[str, pd.DataFrame]
    condition: Condition
    setup_name: str

    # --- value resolution helpers ------------------------------------------ #

    def _series(self, column: str, timeframe: str) -> pd.Series:
        """Return a column's series, raising a clear error if it's absent."""
        if timeframe not in self.market_state:
            raise ValueError(
                f"Setup '{self.setup_name}': no market data for timeframe "
                f"'{timeframe}' (have {sorted(self.market_state)})"
            )
        frame = self.market_state[timeframe]
        if column not in frame.columns:
            raise ValueError(
                f"Setup '{self.setup_name}': column '{column}' not computed on "
                f"{timeframe} (available: {list(frame.columns)})"
            )
        return frame[column]

    @staticmethod
    def _at(series: pd.Series, lookback: int) -> float | None:
        """Value ``lookback`` candles back (0 = latest); None if unavailable."""
        if lookback < 0 or len(series) < lookback + 1:
            return None
        value = series.iloc[-1 - lookback]
        if pd.isna(value):
            return None
        return float(value)

    def left_at(self, lookback: int) -> float | None:
        """The condition's left value ``lookback`` candles back."""
        series = self._series(self.condition.left, self.condition.timeframe)
        return self._at(series, lookback)

    def right_at(self, extra_lookback: int = 0) -> float | None:
        """The condition's right value; a constant, or a reference resolved.

        ``extra_lookback`` shifts a reference further back (for cross detection);
        constants ignore it.
        """
        right = self.condition.right
        if right is None:
            return None
        if isinstance(right, Reference):
            series = self._series(right.column, right.timeframe)
            return self._at(series, right.lookback + extra_lookback)
        return float(right)


# --------------------------------------------------------------------------- #
# Operators — each is one registry entry.
# --------------------------------------------------------------------------- #


def _compare(ctx: _Context, symbol: str, test: Callable[[float, float], bool]) -> tuple[bool, str]:
    """Shared body for the comparison operators."""
    left = ctx.left_at(ctx.condition.lookback)
    right = ctx.right_at()
    label = ctx.condition.describe()
    if left is None or right is None:
        return False, f"{label} — insufficient data"
    ok = test(left, right)
    return ok, f"{label} ({left:g} {symbol} {right:g})"


@operator(">")
def _gt(ctx: _Context) -> tuple[bool, str]:
    """Left greater than right."""
    return _compare(ctx, ">", lambda a, b: a > b)


@operator("<")
def _lt(ctx: _Context) -> tuple[bool, str]:
    """Left less than right."""
    return _compare(ctx, "<", lambda a, b: a < b)


@operator(">=")
def _ge(ctx: _Context) -> tuple[bool, str]:
    """Left greater than or equal to right."""
    return _compare(ctx, ">=", lambda a, b: a >= b - _FLOAT_TOL)


@operator("<=")
def _le(ctx: _Context) -> tuple[bool, str]:
    """Left less than or equal to right."""
    return _compare(ctx, "<=", lambda a, b: a <= b + _FLOAT_TOL)


@operator("==")
def _eq(ctx: _Context) -> tuple[bool, str]:
    """Left equal to right within float tolerance."""
    return _compare(ctx, "==", lambda a, b: abs(a - b) <= _FLOAT_TOL)


@operator("crosses_above")
def _crosses_above(ctx: _Context) -> tuple[bool, str]:
    """Left was at/below right on the previous candle and is above it now."""
    label = ctx.condition.describe()
    now_left = ctx.left_at(ctx.condition.lookback)
    prev_left = ctx.left_at(ctx.condition.lookback + 1)
    now_right = ctx.right_at()
    prev_right = ctx.right_at(extra_lookback=1)
    if None in (now_left, prev_left, now_right, prev_right):
        return False, f"{label} — insufficient data (needs 2 candles)"
    crossed = (prev_left - prev_right <= _FLOAT_TOL) and (
        now_left - now_right > _FLOAT_TOL
    )
    return crossed, (
        f"{label} (prev {prev_left:g}/{prev_right:g} -> now "
        f"{now_left:g}/{now_right:g})"
    )


@operator("crosses_below")
def _crosses_below(ctx: _Context) -> tuple[bool, str]:
    """Left was at/above right on the previous candle and is below it now."""
    label = ctx.condition.describe()
    now_left = ctx.left_at(ctx.condition.lookback)
    prev_left = ctx.left_at(ctx.condition.lookback + 1)
    now_right = ctx.right_at()
    prev_right = ctx.right_at(extra_lookback=1)
    if None in (now_left, prev_left, now_right, prev_right):
        return False, f"{label} — insufficient data (needs 2 candles)"
    crossed = (prev_left - prev_right >= -_FLOAT_TOL) and (
        now_left - now_right < -_FLOAT_TOL
    )
    return crossed, (
        f"{label} (prev {prev_left:g}/{prev_right:g} -> now "
        f"{now_left:g}/{now_right:g})"
    )


@operator("break_of_structure")
def _break_of_structure(ctx: _Context) -> tuple[bool, str]:
    """Price breaks the prior swing high (or low).

    **Simple swing definition** (documented so the trader can refine later): the
    swing level is the highest ``high`` (``side: high``) or lowest ``low``
    (``side: low``) over the ``lookback`` candles immediately *before* the
    current candle. A break occurs when the current ``left`` value closes beyond
    that level. ``params``: ``lookback`` (default 5), ``side`` (default
    ``"high"``).
    """
    params = ctx.condition.params
    window = int(params.get("lookback", 5))
    side = str(params.get("side", "high"))
    if side not in {"high", "low"}:
        raise ValueError(
            f"Setup '{ctx.setup_name}': break_of_structure 'side' must be "
            f"'high' or 'low', got {side!r}"
        )

    label = ctx.condition.describe() + f" BOS/{side}({window})"
    current = ctx.left_at(ctx.condition.lookback)
    swing_col = "high" if side == "high" else "low"
    try:
        swing_series = ctx._series(swing_col, ctx.condition.timeframe)
    except ValueError:
        raise
    # The window is the `window` candles just before the current candle.
    prior = swing_series.iloc[-(window + 1) : -1]
    if current is None or len(prior) < window or prior.isna().any():
        return False, f"{label} — insufficient data (needs {window + 1} candles)"

    if side == "high":
        level = float(prior.max())
        broken = current > level + _FLOAT_TOL
    else:
        level = float(prior.min())
        broken = current < level - _FLOAT_TOL
    return broken, f"{label} (price {current:g} vs swing {side} {level:g})"


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


def _evaluate_condition(
    condition: Condition,
    market_state: dict[str, pd.DataFrame],
    setup_name: str,
) -> tuple[bool, str]:
    """Evaluate one condition, returning (passed, detail)."""
    fn = _OPERATORS.get(condition.operator)
    if fn is None:  # pragma: no cover - loader already validates operators
        raise ValueError(
            f"Setup '{setup_name}': unknown operator {condition.operator!r}"
        )
    return fn(_Context(market_state, condition, setup_name))


def evaluate(setup: Setup, market_state: dict[str, pd.DataFrame]) -> MatchResult:
    """Evaluate ``setup`` against per-timeframe indicator DataFrames.

    Args:
        setup: The setup to evaluate.
        market_state: Mapping of timeframe code -> indicator DataFrame (from M2),
            each with the latest closed candle as its last row.

    Returns:
        A :class:`MatchResult` with ``matched`` plus per-condition pass/fail
        detail. ``matched`` is ``True`` when every AND-condition passes and, if
        an ``any_of`` group is present, at least one of it passes.

    Raises:
        ValueError: If a condition references a column/timeframe not present in
            ``market_state``.
    """
    passed: list[str] = []
    failed: list[str] = []

    for condition in setup.conditions:
        ok, detail = _evaluate_condition(condition, market_state, setup.name)
        (passed if ok else failed).append(detail)

    and_ok = not failed

    any_ok = True
    if setup.any_of:
        results = [
            _evaluate_condition(c, market_state, setup.name) for c in setup.any_of
        ]
        any_ok = any(ok for ok, _ in results)
        group = "any_of{" + "; ".join(
            f"[{'PASS' if ok else 'FAIL'}] {detail}" for ok, detail in results
        ) + "}"
        (passed if any_ok else failed).append(group)

    return MatchResult(
        setup_name=setup.name,
        matched=and_ok and any_ok,
        passed=passed,
        failed=failed,
    )
