"""Ferramentas (Tools) tipadas para Agentic RAG no Microsoft Agent Framework."""

from collections.abc import Callable
from typing import Annotated, Any

from ia_local.core.observability import get_tracer
from ia_local.rag.hybrid import RetrievedChunk, SearchMode


def build_rag_tools(retriever: Any) -> list[Callable[..., str]]:
    """Cria ferramentas vinculadas ao recuperador Qdrant para uso autônomo pelo agente MAF."""
    tracer = get_tracer("ia_local.tools")

    def listar_submodulos_disponiveis() -> str:
        """Lista todos os submódulos e versões dos Procedimentos de Rede indexados na base."""
        with tracer.start_as_current_span("tool.listar_submodulos_disponiveis") as span:
            info = retriever.list_available_filters()
            submodulos = ", ".join(info.get("submodulos", [])) or "nenhum"
            versoes = ", ".join(info.get("versoes", [])) or "nenhuma"
            total = info.get("total_chunks", 0)
            span.set_attribute("tool.total_chunks", total)
            return (
                f"Base indexada possui {total} trechos.\n"
                f"Submódulos disponíveis: {submodulos}.\n"
                f"Versões disponíveis: {versoes}."
            )

    def buscar_procedimentos_rede(
        consulta: Annotated[
            str,
            "Pergunta ou termos técnicos para buscar nos Procedimentos de Rede do ONS.",
        ],
        submodulo: Annotated[
            str | None,
            "Opcional: número do submódulo para filtrar a busca (ex.: '21.2', '21.3', '6.5').",
        ] = None,
        versao: Annotated[
            str | None,
            "Opcional: versão específica do documento (ex.: '2016.12', 'Rev_1.0').",
        ] = None,
        modo: Annotated[
            SearchMode,
            "Modo de busca: 'hibrida' (recomendado), 'vetorial' ou 'lexical'.",
        ] = "hibrida",
    ) -> str:
        """Busca trechos relevantes dos Procedimentos de Rede do ONS no Qdrant com citações."""
        with tracer.start_as_current_span("tool.buscar_procedimentos_rede") as span:
            span.set_attribute("tool.consulta", consulta)
            span.set_attribute("tool.submodulo", submodulo or "todos")
            span.set_attribute("tool.modo", modo)

            chunks: list[RetrievedChunk] = retriever.retrieve(
                consulta,
                top_k=4,
                submodulo=submodulo or None,
                versao=versao or None,
                mode=modo,
            )
            span.set_attribute("tool.chunks_count", len(chunks))

            if not chunks:
                return "Nenhum trecho encontrado para os critérios informados."

            lines: list[str] = []
            for idx, chunk in enumerate(chunks, start=1):
                lines.append(
                    f"[Trecho {idx}] Submódulo {chunk.submodulo} (versão {chunk.versao}) | "
                    f"Seção: {chunk.secao} | Página: {chunk.pagina}\n{chunk.texto}"
                )
            return "\n\n".join(lines)

    return [listar_submodulos_disponiveis, buscar_procedimentos_rede]
