"""Camada de recuperação (Vetorial, Lexical BM25 e Híbrida RRF) sobre Qdrant + LlamaIndex."""

import json
from typing import Any

from llama_index.core import VectorStoreIndex
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from ia_local.config import Settings, get_settings
from ia_local.rag.hybrid import (
    RetrievedChunk,
    SearchMode,
    lexical_search_bm25,
    reciprocal_rank_fusion,
)


def _extract_text_from_payload(payload: dict[str, Any]) -> str:
    """Extrai o texto do payload salvo pelo LlamaIndex no Qdrant."""
    if "text" in payload and payload["text"]:
        return str(payload["text"])
    raw_content = payload.get("_node_content")
    if isinstance(raw_content, str):
        try:
            parsed = json.loads(raw_content)
            return str(parsed.get("text", ""))
        except json.JSONDecodeError:
            return ""
    return ""


class QdrantRAGRetriever:
    """Recuperador com suporte a busca vetorial, lexical (BM25), híbrida (RRF) e filtros."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client = QdrantClient(
            url=self.settings.qdrant_url,
            api_key=self.settings.qdrant_api_key,
            check_compatibility=False,
        )
        self._embed_model = OllamaEmbedding(
            model_name=self.settings.embed_model,
            base_url=self.settings.ollama_base_url,
        )
        self._vector_store = QdrantVectorStore(
            client=self._client,
            collection_name=self.settings.qdrant_collection,
        )
        self._index = VectorStoreIndex.from_vector_store(
            vector_store=self._vector_store,
            embed_model=self._embed_model,
        )
        self._corpus_cache: list[RetrievedChunk] | None = None

    def _load_corpus(self) -> list[RetrievedChunk]:
        """Carrega os chunks da coleção no Qdrant (com cache em memória) para busca BM25."""
        if self._corpus_cache is not None:
            return self._corpus_cache

        if not self._client.collection_exists(self.settings.qdrant_collection):
            return []

        chunks: list[RetrievedChunk] = []
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=self.settings.qdrant_collection,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                text = _extract_text_from_payload(payload).strip()
                if not text:
                    continue
                chunks.append(
                    RetrievedChunk(
                        texto=text,
                        documento=str(payload.get("documento", "desconhecido")),
                        submodulo=str(payload.get("submodulo", "desconhecido")),
                        versao=str(payload.get("versao", "sem_versao")),
                        secao=str(payload.get("secao", "Geral")),
                        pagina=int(payload.get("pagina", 0)),
                        score=0.0,
                    )
                )
            if offset is None:
                break

        self._corpus_cache = chunks
        return chunks

    def list_available_filters(self) -> dict[str, Any]:
        """Retorna submódulos, versões e total de chunks indexados na coleção do Qdrant."""
        corpus = self._load_corpus()
        submodulos = sorted({c.submodulo for c in corpus if c.submodulo != "desconhecido"})
        versoes = sorted({c.versao for c in corpus if c.versao != "sem_versao"})
        return {
            "total_chunks": len(corpus),
            "submodulos": submodulos,
            "versoes": versoes,
        }

    def _vector_retrieve(
        self,
        query: str,
        *,
        top_k: int,
        submodulo: str | None = None,
        versao: str | None = None,
    ) -> list[RetrievedChunk]:
        """Busca vetorial densa (bge-m3) no Qdrant via LlamaIndex."""
        filters_list: list[MetadataFilter] = []
        if submodulo:
            filters_list.append(MetadataFilter(key="submodulo", value=submodulo))
        if versao:
            filters_list.append(MetadataFilter(key="versao", value=versao))

        metadata_filters = MetadataFilters(filters=filters_list) if filters_list else None
        retriever = self._index.as_retriever(
            similarity_top_k=top_k,
            filters=metadata_filters,
        )
        nodes = retriever.retrieve(query)

        results: list[RetrievedChunk] = []
        for item in nodes:
            meta = item.node.metadata or {}
            results.append(
                RetrievedChunk(
                    texto=item.node.get_content(),
                    documento=str(meta.get("documento", "desconhecido")),
                    submodulo=str(meta.get("submodulo", "desconhecido")),
                    versao=str(meta.get("versao", "sem_versao")),
                    secao=str(meta.get("secao", "Geral")),
                    pagina=int(meta.get("pagina", 0)),
                    score=round(float(item.score or 0.0), 4),
                )
            )
        return results

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        submodulo: str | None = None,
        versao: str | None = None,
        mode: SearchMode = "hibrida",
    ) -> list[RetrievedChunk]:
        """Busca trechos relevantes nos modos híbrido (RRF), vetorial ou lexical (BM25)."""
        k = top_k or self.settings.rag_top_k

        if mode == "vetorial":
            return self._vector_retrieve(query, top_k=k, submodulo=submodulo, versao=versao)

        corpus = self._load_corpus()
        if mode == "lexical":
            return lexical_search_bm25(query, corpus, top_k=k, submodulo=submodulo, versao=versao)

        # Busca híbrida: recupera candidatos de ambos e funde com Reciprocal Rank Fusion
        candidate_k = max(k * 2, 8)
        vector_hits = self._vector_retrieve(
            query, top_k=candidate_k, submodulo=submodulo, versao=versao
        )
        lexical_hits = lexical_search_bm25(
            query, corpus, top_k=candidate_k, submodulo=submodulo, versao=versao
        )
        return reciprocal_rank_fusion(vector_hits, lexical_hits, top_k=k)
