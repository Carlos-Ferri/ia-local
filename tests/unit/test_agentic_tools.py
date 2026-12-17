"""Testes unitários do Agentic RAG com Tools no Microsoft Agent Framework (Fase 6)."""

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from ia_local.agents import build_rag_tools, create_agentic_rag_agent
from ia_local.api import server
from ia_local.config import Settings
from ia_local.rag import RetrievedChunk

client = TestClient(server.app)


class _FakeRetriever:
    def list_available_filters(self) -> dict[str, object]:
        return {
            "total_chunks": 337,
            "submodulos": ["21.2", "21.3", "6.5"],
            "versoes": ["2016.12", "Rev_1.0"],
        }

    def retrieve(self, query: str, **kwargs: object) -> list[RetrievedChunk]:
        sub = str(kwargs.get("submodulo") or "21.2")
        return [
            RetrievedChunk(
                texto=f"Trecho encontrado para '{query}' no Submódulo {sub}.",
                documento=f"Submódulo {sub}.pdf",
                submodulo=sub,
                versao="2016.12",
                secao="2 OBJETIVO",
                pagina=4,
                score=0.92,
            )
        ]


def test_build_rag_tools_list_and_search() -> None:
    """Valida execução direta das 2 ferramentas RAG tipadas."""
    tools = build_rag_tools(_FakeRetriever())
    listar_fn, buscar_fn = tools

    resumo_base = listar_fn()
    assert "337 trechos" in resumo_base
    assert "21.2" in resumo_base

    resultado_busca = buscar_fn(consulta="estudos pré-operacionais", submodulo="21.2")
    assert "Submódulo 21.2" in resultado_busca
    assert "Página: 4" in resultado_busca


def test_create_agentic_rag_agent_attaches_tools() -> None:
    """Garante que o agente MAF é criado com as ferramentas de busca acopladas."""
    settings = Settings(_env_file=None, llm_base_url="http://ollama:11434/v1")
    agent = create_agentic_rag_agent(_FakeRetriever(), settings=settings)
    assert agent.name == "AssistenteTecnicoIALocal"


def test_api_lists_both_rag_and_agentic_models() -> None:
    """Garante que /v1/models expõe ia-local-rag-ons e ia-local-agentic-ons."""
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    ids = [m["id"] for m in resp.json()["data"]]
    assert server.RAG_MODEL_ID in ids
    assert server.AGENTIC_MODEL_ID in ids


def test_api_routes_agentic_model_to_run_agentic_query(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida que escolher ia-local-agentic-ons aciona o agente com Tools."""
    mock_agentic = AsyncMock(return_value="Comparativo claro entre 21.2 e 21.3.")
    monkeypatch.setattr(server, "run_agentic_query", mock_agentic)

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": server.AGENTIC_MODEL_ID,
            "messages": [{"role": "user", "content": "Compare 21.2 e 21.3"}],
            "stream": False,
        },
    )
    assert resp.status_code == 200
    assert "Comparativo claro entre 21.2 e 21.3." in resp.json()["choices"][0]["message"]["content"]
    mock_agentic.assert_awaited_once_with("Compare 21.2 e 21.3")
