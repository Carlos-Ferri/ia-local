"""Camada de RAG corporativo: Docling (parsing/chunking) + LlamaIndex + Qdrant."""

from ia_local.rag.hybrid import (
    RetrievedChunk,
    SearchMode,
    lexical_search_bm25,
    reciprocal_rank_fusion,
    tokenize_pt,
)
from ia_local.rag.metadata import parse_ons_filename
from ia_local.rag.retriever import QdrantRAGRetriever

__all__ = [
    "QdrantRAGRetriever",
    "RetrievedChunk",
    "SearchMode",
    "lexical_search_bm25",
    "parse_ons_filename",
    "reciprocal_rank_fusion",
    "tokenize_pt",
]
