"""Interface Streamlit limpa e focada em respostas claras com fontes (Fase 4B)."""

import asyncio
import time
from collections import defaultdict
from typing import cast

import streamlit as st

from ia_local import __version__
from ia_local.agents import QdrantContextProvider, ask_clear_answer, create_technical_agent
from ia_local.config import get_settings
from ia_local.core.observability import setup_observability
from ia_local.rag import QdrantRAGRetriever, RetrievedChunk, SearchMode

setup_observability()

st.set_page_config(
    page_title="IA Local — Procedimentos de Rede",
    page_icon="⚡",
    layout="centered",
)


@st.cache_resource
def get_retriever() -> QdrantRAGRetriever:
    """Mantém instância única do recuperador Qdrant/LlamaIndex entre interações."""
    return QdrantRAGRetriever(get_settings())


def _summarize_sources(chunks: list[RetrievedChunk]) -> list[str]:
    """Agrupa fontes por (Submódulo, Versão) listando as páginas consultadas sem poluir a tela."""
    grouped: dict[tuple[str, str], set[int]] = defaultdict(set)
    for chunk in chunks:
        grouped[(chunk.submodulo, chunk.versao)].add(chunk.pagina)

    lines: list[str] = []
    for (submodulo, versao), pages in sorted(grouped.items()):
        valid_pages = sorted(p for p in pages if p > 0)
        pages_str = ", ".join(str(p) for p in valid_pages) if valid_pages else "N/A"
        lines.append(f"**Submódulo {submodulo}** (versão `{versao}`) — pág. {pages_str}")
    return lines


def main() -> None:
    """Renderiza interface focada em respostas claras e objetivas sobre os documentos."""
    settings = get_settings()
    retriever = get_retriever()
    filters_info = retriever.list_available_filters()

    st.title("⚡ Assistente de Procedimentos de Rede")
    st.caption(
        f"IA Local v{__version__} • {settings.llm_model} + {settings.embed_model} "
        f"({filters_info['total_chunks']} trechos indexados)"
    )

    with st.sidebar:
        st.header("Filtros e Busca")
        use_rag = st.toggle("Consultar documentos (RAG)", value=True)

        mode_labels = {
            "hibrida": "Híbrida (Vetorial + Palavras-chave)",
            "vetorial": "Vetorial (Semântica)",
            "lexical": "Lexical (Palavras-chave)",
        }
        selected_mode = st.selectbox(
            "Modo de busca",
            options=list(mode_labels.keys()),
            format_func=lambda m: mode_labels[m],
            disabled=not use_rag,
        )

        submodulos = ["Todos", *filters_info["submodulos"]]
        selected_sub = st.selectbox("Submódulo", options=submodulos, disabled=not use_rag)

        versoes = ["Todas", *filters_info["versoes"]]
        selected_ver = st.selectbox("Versão", options=versoes, disabled=not use_rag)

        top_k = st.slider(
            "Contexto consultado (trechos)",
            min_value=3,
            max_value=10,
            value=6,
            disabled=not use_rag,
        )

    examples = [
        "Quais são os objetivos dos estudos pré-operacionais de integração no Submódulo 21.2?",
        "Quais são as responsabilidades do ONS e dos agentes no Submódulo 21.2?",
        "Como funciona a programação de intervenções na Rede de Operação no Submódulo 6.5?",
    ]
    cols = st.columns(len(examples))
    for idx, (col, ex) in enumerate(zip(cols, examples, strict=True)):
        if col.button(f"Exemplo {idx + 1}", key=f"ex_{idx}", use_container_width=True):
            st.session_state["question_input"] = ex

    question = st.text_area(
        "Faça sua pergunta:",
        key="question_input",
        height=90,
        placeholder="Ex.: Quais são os objetivos dos estudos pré-operacionais no Submódulo 21.2?",
    )

    if st.button("Perguntar", type="primary", disabled=not question.strip()):
        sub_filter = None if selected_sub == "Todos" else selected_sub
        ver_filter = None if selected_ver == "Todas" else selected_ver
        mode_value = cast(SearchMode, selected_mode)

        provider: QdrantContextProvider | None = None
        context_providers = None
        if use_rag:
            provider = QdrantContextProvider(
                retriever,
                top_k=top_k,
                submodulo=sub_filter,
                versao=ver_filter,
                mode=mode_value,
                structured_json=False,
            )
            context_providers = [provider]

        agent = create_technical_agent(settings, context_providers=context_providers)

        with st.spinner("Consultando documentos e elaborando resposta..."):
            t0 = time.perf_counter()
            answer = asyncio.run(ask_clear_answer(question.strip(), agent=agent, settings=settings))
            elapsed = time.perf_counter() - t0

        st.markdown(answer)

        st.divider()
        if provider is not None and provider.last_chunks:
            sources = _summarize_sources(provider.last_chunks)
            st.caption(f"Fontes consultadas ({elapsed:.1f} s):")
            for line in sources:
                st.markdown(f"- {line}")
        elif not use_rag:
            st.caption(f"Respondido sem consulta aos documentos ({elapsed:.1f} s).")
        else:
            st.caption(f"Nenhum trecho correspondente encontrado na base ({elapsed:.1f} s).")


if __name__ == "__main__":
    main()
