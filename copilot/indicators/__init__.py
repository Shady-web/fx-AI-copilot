"""Indicator engine package: config-driven indicator computation."""

from copilot.indicators.engine import (
    compute,
    register,
    supported_indicators,
)

__all__ = ["compute", "register", "supported_indicators"]
