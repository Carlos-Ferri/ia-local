"""Configuração do agente técnico usando Microsoft Agent Framework + Ollama."""

from collections.abc import Sequence
from typing import Any

from agent_framework import Agent, ContextProvider
from agent_framework.openai import OpenAIChatClient

from ia_local.agents.schemas import TechnicalResponse
from ia_local.config import Settings, get_settings

DEFAULT_INSTRUCTIONS = (
    "Você é um engenheiro especialista em Procedimentos de Rede do ONS. "
    "Responda sempre em português do Brasil, de forma clara, direta e didática. "
    "Sintetize as informações dos documentos para responder exatamente o que foi "
    "perguntado — não devolva fragmentos soltos nem copie parágrafos crus. "
    "Quando a informação não estiver nos documentos fornecidos, diga isso com clareza."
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
    instructions: str | None = None,
) -> Agent[Any]:
    """Instancia o agente MAF pronto para receber ContextProviders/Tools."""
    client = create_chat_client(settings)
    return Agent(
        client=client,
        name="AssistenteTecnicoIALocal",
        description="Assistente técnico local com suporte a RAG e citações.",
        instructions=instructions or DEFAULT_INSTRUCTIONS,
        context_providers=context_providers,
        tools=tools,
    )


AGENTIC_INSTRUCTIONS = (
    "Você é um engenheiro especialista em Procedimentos de Rede do ONS com acesso a "
    "ferramentas de busca na base documental. SEMPRE use as ferramentas disponíveis para "
    "consultar os submódulos antes de responder. Se o usuário comparar dois submódulos "
    "(ex.: 21.2 e 21.3), faça buscas separadas filtrando cada submódulo e depois sintetize "
    "uma resposta clara e organizada em português do Brasil, citando [Submódulo X, pág. Y]."
)


def create_agentic_rag_agent(
    retriever: Any,
    settings: Settings | None = None,
) -> Agent[Any]:
    """Cria agente MAF com ferramentas autônomas de busca e listagem no Qdrant."""
    from ia_local.agents.tools import build_rag_tools

    tools = build_rag_tools(retriever)
    return create_technical_agent(
        settings,
        tools=tools,
        instructions=AGENTIC_INSTRUCTIONS,
    )


async def ask_clear_answer(
    question: str,
    *,
    agent: Agent[Any] | None = None,
    settings: Settings | None = None,
) -> str:
    """Envia uma pergunta ao agente e retorna uma resposta clara e sintetizada em Markdown."""
    active_agent = agent or create_technical_agent(settings)
    result = await active_agent.run(question, options={"temperature": 0.2})

    text = (result.text or "").strip()
    if text:
        return text

    msg = "O modelo retornou uma resposta vazia."
    raise ValueError(msg)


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
        options={"response_format": TechnicalResponse, "temperature": 0.1},
    )

    if isinstance(result.value, TechnicalResponse):
        return result.value

    if result.text:
        return TechnicalResponse.model_validate_json(result.text)

    msg = "O modelo não retornou um JSON estruturado válido."
    raise ValueError(msg)
