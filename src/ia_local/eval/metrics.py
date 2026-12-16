"""Métricas puras de avaliação de qualidade de recuperação, precisão e latência do RAG."""

import unicodedata

from pydantic import BaseModel


class EvalCase(BaseModel):
    """Caso de teste de avaliação sobre os Procedimentos de Rede."""

    id: str
    pergunta: str
    submodulo_esperado: str
    palavras_chave_esperadas: list[str]


class EvalResult(BaseModel):
    """Resultado individual de avaliação de uma pergunta."""

    id: str
    submodulo_esperado: str
    submodulos_recuperados: list[str]
    hit: bool
    reciprocal_rank: float
    keyword_coverage: float
    has_citation: bool
    latency_seconds: float
    resposta_preview: str


def _normalize(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def compute_hit_rate(retrieved_submodulos: list[str], expected_submodulo: str) -> bool:
    """Retorna True se o submódulo esperado estiver entre os trechos recuperados (Hit@K)."""
    return expected_submodulo in retrieved_submodulos


def compute_reciprocal_rank(retrieved_submodulos: list[str], expected_submodulo: str) -> float:
    """Calcula o Reciprocal Rank (1/posição) do primeiro trecho do submódulo esperado."""
    for idx, sub in enumerate(retrieved_submodulos, start=1):
        if sub == expected_submodulo:
            return round(1.0 / idx, 4)
    return 0.0


def compute_keyword_coverage(answer: str, expected_keywords: list[str]) -> float:
    """Mede a fração (0.0 a 1.0) de termos técnicos esperados presentes na resposta."""
    if not expected_keywords:
        return 1.0
    norm_answer = _normalize(answer)
    matched = sum(1 for kw in expected_keywords if _normalize(kw) in norm_answer)
    return round(matched / len(expected_keywords), 4)
