"""Camada de agentes baseada no Microsoft Agent Framework."""

from ia_local.agents.assistant import (
    ask_structured,
    create_chat_client,
    create_technical_agent,
)
from ia_local.agents.schemas import TechnicalResponse

__all__ = [
    "TechnicalResponse",
    "ask_structured",
    "create_chat_client",
    "create_technical_agent",
]
