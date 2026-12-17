"""Testes unitários dos controles de segurança da API (Fase 7 — Hardening)."""

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from ia_local.api import server
from ia_local.config import Settings

client = TestClient(server.app)


def test_api_blocks_request_without_token_when_key_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rejeita requisições sem Authorization: Bearer quando API_AUTH_KEY está ativa."""
    monkeypatch.setattr(
        server,
        "get_settings",
        lambda: Settings(_env_file=None, api_auth_key="segredo-super-forte"),
    )

    resp = client.get("/v1/models")
    assert resp.status_code == 401


def test_api_blocks_invalid_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rejeita token Bearer incorreto."""
    monkeypatch.setattr(
        server,
        "get_settings",
        lambda: Settings(_env_file=None, api_auth_key="segredo-super-forte"),
    )

    resp = client.get("/v1/models", headers={"Authorization": "Bearer chave-errada"})
    assert resp.status_code == 401


def test_api_allows_valid_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Permite acesso quando o Bearer Token confere com API_AUTH_KEY."""
    monkeypatch.setattr(
        server,
        "get_settings",
        lambda: Settings(_env_file=None, api_auth_key="segredo-super-forte"),
    )

    resp = client.get("/v1/models", headers={"Authorization": "Bearer segredo-super-forte"})
    assert resp.status_code == 200


def test_api_fail_closed_in_production_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Em APP_ENV=production sem API_AUTH_KEY configurada, bloqueia por segurança (503)."""
    monkeypatch.setattr(
        server,
        "get_settings",
        lambda: Settings(_env_file=None, app_env="production", api_auth_key=""),
    )

    resp = client.get("/v1/models")
    assert resp.status_code == 503


def test_api_rejects_oversized_question(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rejeita perguntas que excedem MAX_QUESTION_CHARS (HTTP 413)."""
    monkeypatch.setattr(
        server,
        "get_settings",
        lambda: Settings(_env_file=None, api_auth_key="", max_question_chars=50),
    )
    monkeypatch.setattr(server, "run_rag_query", AsyncMock(return_value=("ok", [])))

    resp = client.post("/ask", json={"question": "a" * 80})
    assert resp.status_code == 413
