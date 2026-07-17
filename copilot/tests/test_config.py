"""Tests for the configuration loader (M0)."""

from __future__ import annotations

from pathlib import Path

import pytest

from copilot.config import (
    Config,
    MT5Credentials,
    load_config,
    load_credentials,
    load_settings,
)


def test_settings_load_and_have_watchlist_and_timeframes() -> None:
    """The default settings.yaml exposes a watchlist and timeframe roles."""
    settings = load_settings()
    assert "data" in settings

    watchlist = settings["data"]["watchlist"]
    assert isinstance(watchlist, list) and watchlist, "watchlist must be non-empty"
    assert "EURUSD" in watchlist

    timeframes = settings["data"]["default_timeframes"]
    assert set(timeframes) == {"entry", "confirmation", "structure"}
    assert timeframes["entry"] == "M5"
    assert timeframes["confirmation"] == "M15"
    assert timeframes["structure"] == "H4"


def test_config_convenience_properties() -> None:
    """Config exposes watchlist / timeframes helpers off the parsed settings."""
    config = load_config()
    assert isinstance(config, Config)
    assert config.watchlist == ["EURUSD"]
    assert config.timeframes["entry"] == "M5"


def test_load_settings_missing_file_raises(tmp_path: Path) -> None:
    """A missing settings file surfaces a clear FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "does_not_exist.yaml")


def test_missing_env_handled_gracefully(tmp_path: Path, monkeypatch) -> None:
    """With no .env and no env vars, credentials load as None (no error)."""
    for var in ("MT5_LOGIN", "MT5_PASSWORD", "MT5_SERVER", "MT5_PATH"):
        monkeypatch.delenv(var, raising=False)

    creds = load_credentials(env_path=tmp_path / "nonexistent.env")
    assert isinstance(creds, MT5Credentials)
    assert creds.login is None
    assert creds.password is None
    assert creds.server is None
    assert creds.path is None
    assert creds.is_complete() is False


def test_credentials_read_from_env(tmp_path: Path, monkeypatch) -> None:
    """Credentials are sourced from the environment, with login coerced to int."""
    monkeypatch.setenv("MT5_LOGIN", "123456")
    monkeypatch.setenv("MT5_PASSWORD", "secret")
    monkeypatch.setenv("MT5_SERVER", "Broker-Demo")
    monkeypatch.setenv("MT5_PATH", "/path/to/terminal64.exe")

    creds = load_credentials(env_path=tmp_path / "nonexistent.env")
    assert creds.login == 123456
    assert creds.password == "secret"
    assert creds.server == "Broker-Demo"
    assert creds.path == "/path/to/terminal64.exe"
    assert creds.is_complete() is True


def test_blank_env_values_become_none(tmp_path: Path, monkeypatch) -> None:
    """Empty/whitespace env values normalize to None rather than empty strings."""
    monkeypatch.setenv("MT5_LOGIN", "")
    monkeypatch.setenv("MT5_PASSWORD", "   ")
    monkeypatch.delenv("MT5_SERVER", raising=False)
    monkeypatch.delenv("MT5_PATH", raising=False)

    creds = load_credentials(env_path=tmp_path / "nonexistent.env")
    assert creds.login is None
    assert creds.password is None
    assert creds.is_complete() is False
