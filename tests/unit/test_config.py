"""Testes unitários das configurações de ambiente."""

import pytest

from ia_local.config import Settings


def test_default_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Garante valores padrão portáveis usando DNS interno do Docker."""
    for var in ("APP_ENV", "LLM_BASE_URL", "LLM_MODEL", "EMBED_MODEL", "QDRANT_URL"):
        monkeypatch.delenv(var, raising=False)

    settings = Settings(_env_file=None)

    assert settings.app_env == "development"
    assert settings.llm_base_url == "http://ollama:11434/v1"
    assert settings.llm_model == "qwen2.5:7b"
    assert settings.qdrant_url == "http://qdrant:6333"


def test_settings_override_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Garante que variáveis de ambiente sobrescrevem os padrões (portabilidade)."""
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("LLM_BASE_URL", "http://vllm-prod:8000/v1")
    monkeypatch.setenv("LLM_MODEL", "qwen2.5:14b")

    settings = Settings(_env_file=None)

    assert settings.app_env == "production"
    assert settings.llm_base_url == "http://vllm-prod:8000/v1"
    assert settings.llm_model == "qwen2.5:14b"
