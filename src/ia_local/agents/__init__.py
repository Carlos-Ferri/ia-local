"""Camada de agentes baseada no Microsoft Agent Framework."""

from ia_local.agents.assistant import (
    ask_clear_answer,
    ask_structured,
    create_chat_client,
    create_technical_agent,
)
from ia_local.agents.rag_provider import QdrantContextProvider, format_chunks_for_prompt
from ia_local.agents.schemas import Citation, TechnicalResponse

__all__ = [
    "Citation",
    "QdrantContextProvider",
    "TechnicalResponse",
    "ask_clear_answer",
    "ask_structured",
    "create_chat_client",
    "create_technical_agent",
    "format_chunks_for_prompt",
]
