"""ContextProvider do Microsoft Agent Framework conectado ao RAG (LlamaIndex + Qdrant)."""

import time
from typing import Any, Protocol

from agent_framework import AgentSession, ContextProvider, SessionContext

from ia_local.core.observability import get_tracer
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


def format_chunks_for_prompt(
    chunks: list[RetrievedChunk],
    *,
    structured_json: bool = True,
    max_context_chars: int = 24000,
) -> str:
    """Formata trechos recuperados como base documental para grounding do LLM."""
    if not chunks:
        if structured_json:
            return (
                "CONTEXTO DOCUMENTAL: Nenhum trecho relevante foi encontrado na base indexada. "
                "Informe claramente que a informação não foi encontrada nos documentos e marque "
                "requer_documentacao=true."
            )
        return (
            "CONTEXTO DOCUMENTAL: Nenhum trecho relevante foi encontrado nos documentos "
            "indexados. Informe isso claramente ao usuário sem inventar informações."
        )

    if structured_json:
        instruction = (
            "Use APENAS os trechos abaixo para fundamentar sua resposta e preencha o campo "
            "`referencias` com os metadados exatos (documento, submodulo, versao, secao, pagina) "
            "das fontes utilizadas. Sintetize com clareza sem inventar dados ausentes nos trechos."
        )
    else:
        instruction = (
            "Use APENAS as informações dos documentos abaixo para responder diretamente à "
            "pergunta do usuário em português claro, fluido e bem organizado. "
            "NÃO copie nem cole os trechos crus: sintetize e explique a resposta de forma "
            "objetiva e compreensível. Ao citar regras, prazos ou responsabilidades, inclua "
            "a referência de forma discreta no texto (ex.: [Submódulo 21.2, pág. 6]). "
            "Se a resposta completa não estiver nos documentos, avise claramente."
        )

    blocks = [
        "BASE DOCUMENTAL RECUPERADA (Procedimentos de Rede do ONS):",
        instruction,
        "",
    ]
    used_chars = 0
    for i, chunk in enumerate(chunks, start=1):
        entry = (
            f"[Fonte {i}] Documento: {chunk.documento} | Submódulo: {chunk.submodulo} | "
            f"Versão: {chunk.versao} | Seção: {chunk.secao} | Página: {chunk.pagina} "
            f"(score={chunk.score})\n{chunk.texto}"
        )
        if used_chars > 0 and used_chars + len(entry) > max_context_chars:
            break
        blocks.append(entry)
        blocks.append("")
        used_chars += len(entry)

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
        structured_json: bool = True,
    ) -> None:
        super().__init__(source_id=source_id)
        self.retriever = retriever
        self.top_k = top_k
        self.submodulo = submodulo
        self.versao = versao
        self.mode = mode
        self.structured_json = structured_json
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

        tracer = get_tracer("ia_local.rag")
        with tracer.start_as_current_span("rag.retrieve") as span:
            t0 = time.perf_counter()
            chunks = self.retriever.retrieve(
                query,
                top_k=self.top_k,
                submodulo=self.submodulo,
                versao=self.versao,
                mode=self.mode,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            span.set_attribute("input.value", query)
            span.set_attribute("rag.mode", self.mode)
            span.set_attribute("rag.chunks_count", len(chunks))
            span.set_attribute(
                "rag.submodulos",
                ", ".join(sorted({c.submodulo for c in chunks})),
            )
            span.set_attribute("rag.latency_ms", elapsed_ms)

        self.last_chunks = chunks
        state["last_chunks_count"] = len(chunks)

        grounding = format_chunks_for_prompt(chunks, structured_json=self.structured_json)
        context.extend_instructions(self.source_id, grounding)
