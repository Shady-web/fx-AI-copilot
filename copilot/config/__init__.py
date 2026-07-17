"""Configuration package: settings + secret loading for the copilot."""

from copilot.config.loader import (
    Config,
    MT5Credentials,
    load_config,
    load_credentials,
    load_settings,
)

__all__ = [
    "Config",
    "MT5Credentials",
    "load_config",
    "load_credentials",
    "load_settings",
]
