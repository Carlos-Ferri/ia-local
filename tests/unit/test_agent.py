"""Testes unitários do agente Microsoft Agent Framework (sem depender de GPU no CI)."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ia_local.agents import TechnicalResponse, ask_structured, create_technical_agent
from ia_local.config import Settings


def test_technical_response_schema_validation() -> None:
    """Valida o contrato Pydantic da resposta estruturada."""
    payload = TechnicalResponse(
        resumo="RAG combina busca em documentos com geração por LLM.",
        pontos_chave=["Reduz alucinações", "Permite citar fontes"],
        nivel_confianca="alto",
        requer_documentacao=False,
    )

    assert payload.nivel_confianca == "alto"
    assert len(payload.pontos_chave) == 2


def test_create_technical_agent_uses_settings() -> None:
    """Garante que o agente é criado com as configurações vindas do Settings."""
    settings = Settings(
        _env_file=None,
        llm_base_url="http://ollama:11434/v1",
        llm_model="qwen2.5:7b",
    )
    agent = create_technical_agent(settings)

    assert agent.name == "AssistenteTecnicoIALocal"


def test_ask_structured_returns_parsed_pydantic_model() -> None:
    """Valida o fluxo principal quando Agent.run retorna result.value hidratado."""
    expected = TechnicalResponse(
        resumo="Resposta estruturada de teste.",
        pontos_chave=["Ponto 1"],
        nivel_confianca="alto",
        requer_documentacao=True,
    )
    fake_agent = SimpleNamespace(
        run=AsyncMock(return_value=SimpleNamespace(value=expected, text=""))
    )

    result = asyncio.run(ask_structured("Qual o procedimento interno X?", agent=fake_agent))

    assert result == expected
    fake_agent.run.assert_awaited_once_with(
        "Qual o procedimento interno X?",
        options={"response_format": TechnicalResponse},
    )


def test_ask_structured_fallback_json_text() -> None:
    """Valida o fallback quando o cliente retorna JSON bruto em result.text."""
    raw_json = (
        '{"resumo": "Resumo via texto JSON", "pontos_chave": ["A"], '
        '"nivel_confianca": "medio", "requer_documentacao": false}'
    )
    fake_agent = SimpleNamespace(
        run=AsyncMock(return_value=SimpleNamespace(value=None, text=raw_json))
    )

    result = asyncio.run(ask_structured("Pergunta teste", agent=fake_agent))

    assert result.resumo == "Resumo via texto JSON"
    assert result.nivel_confianca == "medio"


def test_ask_structured_raises_on_empty_response() -> None:
    """Garante erro explícito se o modelo não retornar nem value nem text."""
    fake_agent = SimpleNamespace(run=AsyncMock(return_value=SimpleNamespace(value=None, text="")))

    with pytest.raises(ValueError, match="JSON estruturado"):
        asyncio.run(ask_structured("Pergunta teste", agent=fake_agent))
