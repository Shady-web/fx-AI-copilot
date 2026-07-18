"""Configuration package: settings + secret loading for the copilot."""

from copilot.config.loader import (
    Config,
    load_config,
    load_settings,
    load_token,
)

__all__ = [
    "Config",
    "load_config",
    "load_settings",
    "load_token",
]
