"""Camada de RAG corporativo: Docling (parsing/chunking) + LlamaIndex + Qdrant."""

from ia_local.rag.metadata import parse_ons_filename
from ia_local.rag.retriever import QdrantRAGRetriever, RetrievedChunk

__all__ = [
    "QdrantRAGRetriever",
    "RetrievedChunk",
    "parse_ons_filename",
]
