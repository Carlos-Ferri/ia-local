"""Testes unitários da API FastAPI OpenAI-compatible."""

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from ia_local.agents import TechnicalResponse
from ia_local.api import server
from ia_local.rag import RetrievedChunk

client = TestClient(server.app)


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        texto="Os estudos pré-operacionais avaliam o impacto no SIN.",
        documento="Submódulo 21.2 2016.12.pdf",
        submodulo="21.2",
        versao="2016.12",
        secao="2 OBJETIVO",
        pagina=4,
        score=0.91,
    )


def test_health_endpoint() -> None:
    """Valida healthcheck básico da API."""
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model"] == server.RAG_MODEL_ID


def test_list_models_openai_format() -> None:
    """Garante que o agente RAG aparece na listagem /v1/models lida pelo Open WebUI."""
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "list"
    assert data["data"][0]["id"] == server.RAG_MODEL_ID


def test_chat_completions_non_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida POST /v1/chat/completions sem streaming com rodapé de fontes."""
    monkeypatch.setattr(
        server,
        "run_rag_query",
        AsyncMock(return_value=("Resposta clara do Submódulo 21.2.", [_sample_chunk()])),
    )

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": server.RAG_MODEL_ID,
            "messages": [{"role": "user", "content": "Explique o Submódulo 21.2"}],
            "stream": False,
        },
    )
    assert resp.status_code == 200
    content = resp.json()["choices"][0]["message"]["content"]
    assert "Resposta clara do Submódulo 21.2." in content
    assert "Submódulo 21.2" in content
    assert "pág. 4" in content


def test_chat_completions_streaming_sse(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida POST /v1/chat/completions com stream=True (formato SSE usado pelo Open WebUI)."""
    monkeypatch.setattr(
        server,
        "run_rag_query",
        AsyncMock(return_value=("Resposta em stream.", [_sample_chunk()])),
    )

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": server.RAG_MODEL_ID,
            "messages": [{"role": "user", "content": "Teste streaming"}],
            "stream": True,
        },
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    assert "Resposta em stream." in resp.text
    assert "data: [DONE]" in resp.text


def test_ask_endpoint_structured_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida POST /ask no modo JSON estruturado para fluxos automatizados."""
    fake_structured = TechnicalResponse(
        resumo="Resumo estruturado para automação.",
        pontos_chave=["Item A"],
        nivel_confianca="alto",
        requer_documentacao=False,
    )
    monkeypatch.setattr(
        server,
        "run_rag_query",
        AsyncMock(return_value=(fake_structured, [_sample_chunk()])),
    )

    resp = client.post(
        "/ask",
        json={"question": "Resumo do Submódulo 21.2", "structured": True},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["structured_response"]["resumo"] == "Resumo estruturado para automação."
    assert body["sources"][0]["submodulo"] == "21.2"
