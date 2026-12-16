"""Schemas Pydantic para saídas JSON estruturadas dos agentes."""

from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """Referência rastreável de um trecho utilizado na resposta."""

    documento: str = Field(description="Nome do arquivo PDF fonte.")
    submodulo: str = Field(description="Número do submódulo (ex.: 21.2).")
    versao: str = Field(description="Versão ou revisão do documento (ex.: 2016.12, Rev_1.0).")
    secao: str = Field(description="Título/seção onde o trecho foi encontrado.")
    pagina: int = Field(description="Número da página no PDF.")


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
    referencias: list[Citation] = Field(
        default_factory=list,
        description="Fontes documentais exatas utilizadas para fundamentar a resposta.",
    )
