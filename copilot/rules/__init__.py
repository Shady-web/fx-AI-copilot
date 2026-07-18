"""Rules package: config-driven setup schema + evaluation engine."""

from copilot.rules.engine import (
    MatchResult,
    evaluate,
    operator,
    supported_operators,
)
from copilot.rules.schema import (
    Condition,
    Reference,
    Setup,
    SetupConfigError,
    load_setups,
    parse_setups,
)

__all__ = [
    "Condition",
    "MatchResult",
    "Reference",
    "Setup",
    "SetupConfigError",
    "evaluate",
    "load_setups",
    "operator",
    "parse_setups",
    "supported_operators",
]
