"""Schemas Pydantic para saídas JSON estruturadas dos agentes."""

from typing import Literal

from pydantic import BaseModel, Field


class TechnicalResponse(BaseModel):
    """Contrato estruturado de resposta técnica do assistente."""

    resumo: str = Field(
        description="Resposta objetiva e clara em português para a pergunta do usuário."
    )
    pontos_chave: list[str] = Field(
        default_factory=list,
        description="Lista concisa com os principais pontos técnicos da resposta.",
    )
    nivel_confianca: Literal["alto", "medio", "baixo"] = Field(
        description="Grau de confiança na resposta com base no conhecimento disponível."
    )
    requer_documentacao: bool = Field(
        description=(
            "True se a pergunta depender de documentos internos/normas específicas "
            "ainda não fornecidos no contexto."
        )
    )
