"""ContextProvider do Microsoft Agent Framework conectado ao RAG (LlamaIndex + Qdrant)."""

from typing import Any, Protocol

from agent_framework import AgentSession, ContextProvider, SessionContext

from ia_local.rag.hybrid import RetrievedChunk, SearchMode


class SupportsRetrieve(Protocol):
    """Protocolo mínimo de recuperador RAG (facilita mocks em testes unitários)."""

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        submodulo: str | None = None,
        versao: str | None = None,
        mode: SearchMode = "hibrida",
    ) -> list[RetrievedChunk]: ...


def format_chunks_for_prompt(chunks: list[RetrievedChunk]) -> str:
    """Formata trechos recuperados com citações explícitas para grounding do LLM."""
    if not chunks:
        return (
            "CONTEXTO DOCUMENTAL: Nenhum trecho relevante foi encontrado na base indexada. "
            "Informe claramente que a informação não foi encontrada nos documentos e marque "
            "requer_documentacao=true."
        )

    blocks = [
        "CONTEXTO DOCUMENTAL RECUPERADO (Procedimentos de Rede do ONS):",
        "Use APENAS os trechos abaixo para fundamentar sua resposta e preencha o campo "
        "`referencias` com os metadados exatos (documento, submodulo, versao, secao, pagina) "
        "das fontes utilizadas. Não invente dados ausentes nos trechos.",
        "",
    ]
    for i, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[Fonte {i}] Documento: {chunk.documento} | Submódulo: {chunk.submodulo} | "
            f"Versão: {chunk.versao} | Seção: {chunk.secao} | Página: {chunk.pagina} "
            f"(score={chunk.score})\n{chunk.texto}"
        )
        blocks.append("")

    return "\n".join(blocks).strip()


class QdrantContextProvider(ContextProvider):
    """Injeta automaticamente trechos do Qdrant antes de cada execução do agente MAF."""

    def __init__(
        self,
        retriever: SupportsRetrieve,
        *,
        source_id: str = "qdrant_rag",
        top_k: int | None = None,
        submodulo: str | None = None,
        versao: str | None = None,
        mode: SearchMode = "hibrida",
    ) -> None:
        super().__init__(source_id=source_id)
        self.retriever = retriever
        self.top_k = top_k
        self.submodulo = submodulo
        self.versao = versao
        self.mode = mode
        self.last_chunks: list[RetrievedChunk] = []

    async def before_run(
        self,
        *,
        agent: Any,
        session: AgentSession,
        context: SessionContext,
        state: dict[str, Any],
    ) -> None:
        """Intercepta a pergunta do usuário, busca no Qdrant e injeta o contexto no prompt."""
        input_messages = getattr(context, "input_messages", None) or []
        messages = list(input_messages) or list(context.get_messages())
        query = ""
        for msg in reversed(messages):
            text = getattr(msg, "text", None)
            if text:
                query = str(text).strip()
                break

        if not query:
            return

        chunks = self.retriever.retrieve(
            query,
            top_k=self.top_k,
            submodulo=self.submodulo,
            versao=self.versao,
            mode=self.mode,
        )
        self.last_chunks = chunks
        state["last_chunks_count"] = len(chunks)

        grounding = format_chunks_for_prompt(chunks)
        context.extend_instructions(self.source_id, grounding)
