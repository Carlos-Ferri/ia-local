"""Busca lexical (BM25) e fusão híbrida via Reciprocal Rank Fusion (RRF)."""

import re
import unicodedata
from typing import Literal

from pydantic import BaseModel
from rank_bm25 import BM25Okapi

SearchMode = Literal["hibrida", "vetorial", "lexical"]

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")


class RetrievedChunk(BaseModel):
    """Trecho recuperado do Qdrant com metadados completos para rastreabilidade."""

    texto: str
    documento: str
    submodulo: str
    versao: str
    secao: str
    pagina: int
    score: float


def tokenize_pt(text: str) -> list[str]:
    """Normaliza acentos e tokeniza preservando códigos técnicos como 21.2 e 7.8."""
    normalized = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return TOKEN_RE.findall(without_accents)


def lexical_search_bm25(
    query: str,
    corpus: list[RetrievedChunk],
    *,
    top_k: int = 5,
    submodulo: str | None = None,
    versao: str | None = None,
) -> list[RetrievedChunk]:
    """Executa busca lexical BM25 sobre os chunks filtrados por metadados."""
    filtered = [
        chunk
        for chunk in corpus
        if (not submodulo or chunk.submodulo == submodulo)
        and (not versao or chunk.versao == versao)
    ]
    if not filtered:
        return []

    tokenized_docs = [tokenize_pt(f"{c.secao} {c.submodulo} {c.texto}") for c in filtered]
    query_tokens = tokenize_pt(query)
    if not query_tokens:
        return []

    if len(filtered) == 1:
        doc_set = set(tokenized_docs[0])
        query_set = set(query_tokens)
        overlap = len(doc_set & query_set) / len(query_set)
        if overlap <= 0.0:
            return []
        return [filtered[0].model_copy(update={"score": round(overlap, 4)})]

    bm25 = BM25Okapi(tokenized_docs)
    scores = bm25.get_scores(query_tokens)

    ranked = sorted(
        zip(filtered, scores, strict=True),
        key=lambda pair: float(pair[1]),
        reverse=True,
    )

    results: list[RetrievedChunk] = []
    for chunk, score in ranked[:top_k]:
        if float(score) <= 0.0:
            continue
        results.append(chunk.model_copy(update={"score": round(float(score), 4)}))
    return results


def _chunk_key(chunk: RetrievedChunk) -> tuple[str, int, str]:
    """Chave estável para deduplicar trechos entre busca vetorial e lexical."""
    return (chunk.documento, chunk.pagina, chunk.texto[:160])


def reciprocal_rank_fusion(
    vector_results: list[RetrievedChunk],
    lexical_results: list[RetrievedChunk],
    *,
    top_k: int = 5,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Combina rankings vetorial e lexical usando Reciprocal Rank Fusion (RRF)."""
    scores: dict[tuple[str, int, str], float] = {}
    items: dict[tuple[str, int, str], RetrievedChunk] = {}

    for rank, chunk in enumerate(vector_results, start=1):
        key = _chunk_key(chunk)
        scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
        items.setdefault(key, chunk)

    for rank, chunk in enumerate(lexical_results, start=1):
        key = _chunk_key(chunk)
        scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
        items.setdefault(key, chunk)

    ordered = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    return [
        items[key].model_copy(update={"score": round(score, 4)}) for key, score in ordered[:top_k]
    ]
