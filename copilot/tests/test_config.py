"""Tests for the configuration loader (M0)."""

from __future__ import annotations

from pathlib import Path

import pytest

from copilot.config import (
    Config,
    load_config,
    load_settings,
    load_token,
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


def test_missing_token_handled_gracefully(tmp_path: Path, monkeypatch) -> None:
    """With no .env and no env var, the token loads as None (no error)."""
    monkeypatch.delenv("TIINGO_API_TOKEN", raising=False)
    token = load_token(env_path=tmp_path / "nonexistent.env")
    assert token is None


def test_token_read_from_env(tmp_path: Path, monkeypatch) -> None:
    """The token is sourced from the environment."""
    monkeypatch.setenv("TIINGO_API_TOKEN", "abc123")
    token = load_token(env_path=tmp_path / "nonexistent.env")
    assert token == "abc123"


def test_blank_token_becomes_none(tmp_path: Path, monkeypatch) -> None:
    """An empty/whitespace token normalizes to None rather than an empty string."""
    monkeypatch.setenv("TIINGO_API_TOKEN", "   ")
    token = load_token(env_path=tmp_path / "nonexistent.env")
    assert token is None


def test_config_has_token_flag(tmp_path: Path, monkeypatch) -> None:
    """Config.has_token reflects whether a token is configured."""
    monkeypatch.setenv("TIINGO_API_TOKEN", "abc123")
    config = load_config(env_path=tmp_path / "nonexistent.env")
    assert config.tiingo_token == "abc123"
    assert config.has_token is True

    monkeypatch.delenv("TIINGO_API_TOKEN", raising=False)
    config2 = load_config(env_path=tmp_path / "nonexistent.env")
    assert config2.has_token is False
