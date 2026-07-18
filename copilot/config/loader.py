"""Configuration loader for the forex copilot.

Reads non-secret settings from ``settings.yaml`` and merges the runtime secret
(the Tiingo API token) from the environment / a ``.env`` file. The token is
never read from YAML and never hardcoded.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# Directory containing this module (``copilot/config``).
_CONFIG_DIR = Path(__file__).resolve().parent
# Default location of the settings file.
DEFAULT_SETTINGS_PATH = _CONFIG_DIR / "settings.yaml"
# Repo-level ``.env`` sits alongside the ``copilot`` package.
DEFAULT_ENV_PATH = _CONFIG_DIR.parent / ".env"

# Environment variable holding the Tiingo API token.
TIINGO_TOKEN_ENV = "TIINGO_API_TOKEN"


@dataclass(frozen=True)
class Config:
    """Fully resolved copilot configuration.

    ``settings`` holds the parsed YAML (non-secret) config; ``tiingo_token``
    holds the secret merged in from the environment (``None`` if unset).
    """

    settings: dict[str, Any] = field(default_factory=dict)
    tiingo_token: str | None = None

    @property
    def watchlist(self) -> list[str]:
        """Symbols the monitor should watch (from ``data.watchlist``)."""
        return list(self.settings.get("data", {}).get("watchlist", []))

    @property
    def timeframes(self) -> dict[str, str]:
        """Timeframe-role mapping (from ``data.default_timeframes``)."""
        return dict(self.settings.get("data", {}).get("default_timeframes", {}))

    @property
    def has_token(self) -> bool:
        """Return ``True`` when a Tiingo token is configured."""
        return bool(self.tiingo_token)


def load_settings(path: str | Path | None = None) -> dict[str, Any]:
    """Load and parse the non-secret settings YAML.

    Args:
        path: Optional override for the settings file location. Defaults to
            ``copilot/config/settings.yaml``.

    Returns:
        The parsed YAML as a dict (empty dict if the file is empty).

    Raises:
        FileNotFoundError: If the settings file does not exist.
    """
    settings_path = Path(path) if path is not None else DEFAULT_SETTINGS_PATH
    if not settings_path.exists():
        raise FileNotFoundError(f"Settings file not found: {settings_path}")
    with settings_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    return loaded or {}


def load_token(env_path: str | Path | None = None) -> str | None:
    """Load the Tiingo API token from the environment, optionally via ``.env``.

    A missing ``.env`` file is handled gracefully: an unset variable yields
    ``None`` rather than an error.

    Args:
        env_path: Optional override for the ``.env`` file location. Defaults to
            the repo-level ``.env`` beside the ``copilot`` package.

    Returns:
        The token string, or ``None`` if unset/blank.
    """
    resolved_env = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    # ``load_dotenv`` is a no-op that returns False when the file is absent; it
    # never raises, so a missing .env is handled gracefully.
    if resolved_env.exists():
        load_dotenv(resolved_env, override=False)
    return _clean(os.getenv(TIINGO_TOKEN_ENV))


def load_config(
    settings_path: str | Path | None = None,
    env_path: str | Path | None = None,
) -> Config:
    """Load the full configuration: YAML settings merged with the env token.

    Args:
        settings_path: Optional override for the settings YAML location.
        env_path: Optional override for the ``.env`` location.

    Returns:
        A resolved :class:`Config` instance.
    """
    return Config(
        settings=load_settings(settings_path),
        tiingo_token=load_token(env_path),
    )


def _clean(value: str | None) -> str | None:
    """Normalize an env value: empty/whitespace-only strings become ``None``."""
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None
