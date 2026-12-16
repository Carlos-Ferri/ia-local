"""Camada de recuperação semântica (LlamaIndex + Qdrant + Ollama Embeddings)."""

from llama_index.core import VectorStoreIndex
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from pydantic import BaseModel
from qdrant_client import QdrantClient

from ia_local.config import Settings, get_settings


class RetrievedChunk(BaseModel):
    """Trecho recuperado do Qdrant com metadados completos para rastreabilidade."""

    texto: str
    documento: str
    submodulo: str
    versao: str
    secao: str
    pagina: int
    score: float


class QdrantRAGRetriever:
    """Recuperador semântico sobre Qdrant via LlamaIndex com suporte a filtros de metadados."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client = QdrantClient(url=self.settings.qdrant_url, check_compatibility=False)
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

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        submodulo: str | None = None,
        versao: str | None = None,
    ) -> list[RetrievedChunk]:
        """Busca os trechos mais relevantes no Qdrant, opcionalmente filtrando por metadados."""
        filters_list: list[MetadataFilter] = []
        if submodulo:
            filters_list.append(MetadataFilter(key="submodulo", value=submodulo))
        if versao:
            filters_list.append(MetadataFilter(key="versao", value=versao))

        metadata_filters = MetadataFilters(filters=filters_list) if filters_list else None
        retriever = self._index.as_retriever(
            similarity_top_k=top_k or self.settings.rag_top_k,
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
