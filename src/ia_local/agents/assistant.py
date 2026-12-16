"""Configuração do agente técnico usando Microsoft Agent Framework + Ollama."""

from collections.abc import Sequence
from typing import Any

from agent_framework import Agent, ContextProvider
from agent_framework.openai import OpenAIChatClient

from ia_local.agents.schemas import TechnicalResponse
from ia_local.config import Settings, get_settings

DEFAULT_INSTRUCTIONS = (
    "Você é um assistente técnico corporativo. Responda sempre em português do Brasil, "
    "de forma objetiva, precisa e estruturada. Se a pergunta depender de documentos "
    "internos específicos que não foram fornecidos no contexto, sinalize isso "
    "explicitamente marcando requer_documentacao=true."
)


def create_chat_client(settings: Settings | None = None) -> OpenAIChatClient:
    """Cria cliente OpenAI-compatible apontando para o runtime configurado no .env."""
    cfg = settings or get_settings()
    return OpenAIChatClient(
        model=cfg.llm_model,
        base_url=cfg.llm_base_url,
        api_key=cfg.llm_api_key,
    )


def create_technical_agent(
    settings: Settings | None = None,
    *,
    context_providers: Sequence[ContextProvider] | None = None,
    tools: Sequence[Any] | None = None,
) -> Agent[Any]:
    """Instancia o agente MAF pronto para receber ContextProviders/Tools na Fase 4."""
    client = create_chat_client(settings)
    return Agent(
        client=client,
        name="AssistenteTecnicoIALocal",
        description="Assistente técnico local com saída estruturada e suporte a RAG.",
        instructions=DEFAULT_INSTRUCTIONS,
        context_providers=context_providers,
        tools=tools,
    )


async def ask_structured(
    question: str,
    *,
    agent: Agent[Any] | None = None,
    settings: Settings | None = None,
) -> TechnicalResponse:
    """Envia uma pergunta ao agente e retorna a resposta validada em TechnicalResponse."""
    active_agent = agent or create_technical_agent(settings)
    result = await active_agent.run(
        question,
        options={"response_format": TechnicalResponse},
    )

    if isinstance(result.value, TechnicalResponse):
        return result.value

    if result.text:
        return TechnicalResponse.model_validate_json(result.text)

    msg = "O modelo não retornou um JSON estruturado válido."
    raise ValueError(msg)
