"""Typed structures for config-driven trading setups (M3).

A **Setup** is a named strategy: an ordered list of **Conditions** that must all
pass (AND), plus an optional ``any_of`` group (OR). A **Condition** references a
value (indicator column or price field) on a given timeframe, an operator, and a
target — either a constant or another value (a :class:`Reference`).

Nothing here is strategy-specific: the trader's real setups arrive later as YAML
and are parsed into these objects. The loader validates config and raises clear
errors on malformed input.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Operators that compare the left value to a right target (constant/reference).
_COMPARISON_OPERATORS = {">", "<", ">=", "<=", "=="}
# Operators that need a right target which is a series (constant or reference).
_CROSS_OPERATORS = {"crosses_above", "crosses_below"}
# Operators whose target is described by ``params`` rather than ``right``.
_PARAM_OPERATORS = {"break_of_structure"}
VALID_OPERATORS = _COMPARISON_OPERATORS | _CROSS_OPERATORS | _PARAM_OPERATORS

VALID_DIRECTIONS = {"long", "short"}


@dataclass(frozen=True)
class Reference:
    """A reference to another computed value (for the right side of a condition).

    Attributes:
        column: Indicator column or price field (e.g. ``"ema_50"``, ``"close"``).
        timeframe: Timeframe code the value lives on (e.g. ``"H4"``).
        lookback: Candles back from the latest closed candle (0 = latest).
    """

    column: str
    timeframe: str
    lookback: int = 0


@dataclass(frozen=True)
class Condition:
    """A single condition within a setup.

    Attributes:
        left: Indicator column or price field being tested.
        timeframe: Timeframe the ``left`` value lives on.
        operator: One of :data:`VALID_OPERATORS`.
        right: The target — a constant number, a :class:`Reference`, or ``None``
            for operators (e.g. ``break_of_structure``) that use ``params``.
        lookback: Candles back the ``left`` value points to (0 = latest closed).
        params: Operator-specific options (e.g. ``{"lookback": 5, "side": "high"}``
            for ``break_of_structure``).
    """

    left: str
    timeframe: str
    operator: str
    right: float | int | Reference | None = None
    lookback: int = 0
    params: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        """Short human label used in match results, e.g. ``rsi_14(M5) < 30``."""
        target = ""
        if isinstance(self.right, Reference):
            target = f" {self.right.column}({self.right.timeframe})"
        elif self.right is not None:
            target = f" {self.right}"
        lb = f"[-{self.lookback}]" if self.lookback else ""
        return f"{self.left}({self.timeframe}){lb} {self.operator}{target}".strip()


@dataclass(frozen=True)
class Setup:
    """A named strategy: AND-conditions plus an optional OR group.

    Attributes:
        name: Unique setup name.
        conditions: Ordered conditions that must **all** pass (AND). Non-empty.
        any_of: Optional group where **at least one** must pass (OR).
        description: Optional human description.
        direction: Optional ``"long"`` / ``"short"``.
    """

    name: str
    conditions: list[Condition]
    any_of: list[Condition] = field(default_factory=list)
    description: str | None = None
    direction: str | None = None


class SetupConfigError(ValueError):
    """Raised when setup YAML is malformed."""


def _parse_reference(data: dict[str, Any], where: str) -> Reference:
    """Parse a right-hand ``Reference`` mapping."""
    if "column" not in data or "timeframe" not in data:
        raise SetupConfigError(
            f"{where}: a reference target needs 'column' and 'timeframe', "
            f"got {data!r}"
        )
    return Reference(
        column=str(data["column"]),
        timeframe=str(data["timeframe"]),
        lookback=int(data.get("lookback", 0)),
    )


def _parse_right(raw: Any, where: str) -> float | int | Reference | None:
    """Parse the ``right`` field: constant number, reference mapping, or None."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        return _parse_reference(raw, where)
    if isinstance(raw, bool):  # guard: YAML true/false is not a valid target
        raise SetupConfigError(f"{where}: 'right' must be a number or reference")
    if isinstance(raw, (int, float)):
        return raw
    raise SetupConfigError(
        f"{where}: 'right' must be a number, a reference mapping, or omitted; "
        f"got {raw!r}"
    )


def _parse_condition(data: dict[str, Any], where: str) -> Condition:
    """Parse and validate a single condition mapping."""
    for required in ("left", "timeframe", "operator"):
        if required not in data:
            raise SetupConfigError(f"{where}: condition missing '{required}'")

    operator = str(data["operator"])
    if operator not in VALID_OPERATORS:
        raise SetupConfigError(
            f"{where}: unknown operator {operator!r}. "
            f"Valid: {', '.join(sorted(VALID_OPERATORS))}"
        )

    return Condition(
        left=str(data["left"]),
        timeframe=str(data["timeframe"]),
        operator=operator,
        right=_parse_right(data.get("right"), where),
        lookback=int(data.get("lookback", 0)),
        params=dict(data.get("params", {})),
    )


def _parse_setup(data: dict[str, Any]) -> Setup:
    """Parse and validate a single setup mapping."""
    name = data.get("name")
    if not name:
        raise SetupConfigError("Setup missing 'name'")
    where = f"Setup '{name}'"

    raw_conditions = data.get("conditions") or []
    if not raw_conditions:
        raise SetupConfigError(f"{where}: 'conditions' must be a non-empty list")

    conditions = [
        _parse_condition(c, f"{where} condition[{i}]")
        for i, c in enumerate(raw_conditions)
    ]
    any_of = [
        _parse_condition(c, f"{where} any_of[{i}]")
        for i, c in enumerate(data.get("any_of") or [])
    ]

    direction = data.get("direction")
    if direction is not None and direction not in VALID_DIRECTIONS:
        raise SetupConfigError(
            f"{where}: direction must be one of {sorted(VALID_DIRECTIONS)}, "
            f"got {direction!r}"
        )

    return Setup(
        name=str(name),
        conditions=conditions,
        any_of=any_of,
        description=data.get("description"),
        direction=direction,
    )


def parse_setups(data: dict[str, Any]) -> list[Setup]:
    """Parse a ``{'setups': [...]}`` mapping into validated :class:`Setup` objects."""
    setups_raw = data.get("setups")
    if setups_raw is None:
        raise SetupConfigError("Config must have a top-level 'setups' list")
    if not isinstance(setups_raw, list) or not setups_raw:
        raise SetupConfigError("'setups' must be a non-empty list")

    setups = [_parse_setup(s) for s in setups_raw]

    names = [s.name for s in setups]
    duplicates = {n for n in names if names.count(n) > 1}
    if duplicates:
        raise SetupConfigError(f"Duplicate setup names: {sorted(duplicates)}")
    return setups


def load_setups(path: str | Path) -> list[Setup]:
    """Load and validate setups from a YAML file.

    Args:
        path: Path to a YAML file with a top-level ``setups:`` list.

    Returns:
        The parsed, validated setups.

    Raises:
        FileNotFoundError: If the file does not exist.
        SetupConfigError: If the config is malformed.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Setup file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return parse_setups(data)
