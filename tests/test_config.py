"""Tests for agrosage.config.

monkeypatch is a pytest helper that sets/removes environment variables for one
test only. load_env_file=False keeps the tests independent of any real .env.
"""

import pytest

from agrosage.config import DEFAULT_GEMINI_MODEL, ConfigError, get_settings


def test_missing_api_key_raises_config_error(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(ConfigError, match="GOOGLE_API_KEY"):
        get_settings(load_env_file=False)


def test_blank_api_key_raises_config_error(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "   ")

    with pytest.raises(ConfigError):
        get_settings(load_env_file=False)


def test_reads_api_key_and_uses_default_model(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    settings = get_settings(load_env_file=False)

    assert settings.google_api_key == "test-key"
    assert settings.gemini_model == DEFAULT_GEMINI_MODEL


def test_model_can_be_overridden(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "some-other-model")

    assert get_settings(load_env_file=False).gemini_model == "some-other-model"
