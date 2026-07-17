"""Configuration loader for the forex copilot.

Reads non-secret settings from ``settings.yaml`` and merges runtime secrets
(MT5 credentials) from the environment / a ``.env`` file. Secrets are never
read from YAML and never hardcoded.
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


@dataclass(frozen=True)
class MT5Credentials:
    """MetaTrader5 terminal credentials sourced from the environment.

    Any field may be ``None`` when the corresponding environment variable is
    unset (for example when no ``.env`` file exists). Callers that actually
    need a live terminal should validate with :meth:`is_complete`.
    """

    login: int | None = None
    password: str | None = None
    server: str | None = None
    path: str | None = None

    def is_complete(self) -> bool:
        """Return ``True`` when every credential needed to connect is present."""
        return all(
            value is not None
            for value in (self.login, self.password, self.server, self.path)
        )


@dataclass(frozen=True)
class Config:
    """Fully resolved copilot configuration.

    ``settings`` holds the parsed YAML (non-secret) config; ``credentials``
    holds secrets merged in from the environment.
    """

    settings: dict[str, Any] = field(default_factory=dict)
    credentials: MT5Credentials = field(default_factory=MT5Credentials)

    @property
    def watchlist(self) -> list[str]:
        """Symbols the monitor should watch (from ``data.watchlist``)."""
        return list(self.settings.get("data", {}).get("watchlist", []))

    @property
    def timeframes(self) -> dict[str, str]:
        """Timeframe-role mapping (from ``data.default_timeframes``)."""
        return dict(self.settings.get("data", {}).get("default_timeframes", {}))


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


def load_credentials(env_path: str | Path | None = None) -> MT5Credentials:
    """Load MT5 credentials from the environment, optionally via a ``.env`` file.

    A missing ``.env`` file is handled gracefully: environment variables that
    are unset simply produce ``None`` fields rather than an error.

    Args:
        env_path: Optional override for the ``.env`` file location. Defaults to
            the repo-level ``.env`` beside the ``copilot`` package.

    Returns:
        Parsed :class:`MT5Credentials` (fields may be ``None``).
    """
    resolved_env = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    # ``load_dotenv`` is a no-op that returns False when the file is absent; it
    # never raises, so a missing .env is handled gracefully.
    if resolved_env.exists():
        load_dotenv(resolved_env, override=False)

    raw_login = os.getenv("MT5_LOGIN")
    login: int | None = None
    if raw_login is not None and raw_login.strip() != "":
        try:
            login = int(raw_login)
        except ValueError:
            raise ValueError(
                f"MT5_LOGIN must be an integer, got: {raw_login!r}"
            ) from None

    return MT5Credentials(
        login=login,
        password=_clean(os.getenv("MT5_PASSWORD")),
        server=_clean(os.getenv("MT5_SERVER")),
        path=_clean(os.getenv("MT5_PATH")),
    )


def load_config(
    settings_path: str | Path | None = None,
    env_path: str | Path | None = None,
) -> Config:
    """Load the full configuration: YAML settings merged with env secrets.

    Args:
        settings_path: Optional override for the settings YAML location.
        env_path: Optional override for the ``.env`` location.

    Returns:
        A resolved :class:`Config` instance.
    """
    return Config(
        settings=load_settings(settings_path),
        credentials=load_credentials(env_path),
    )


def _clean(value: str | None) -> str | None:
    """Normalize an env value: empty/whitespace-only strings become ``None``."""
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None
