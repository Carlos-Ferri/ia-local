"""Interface Streamlit para consultas RAG com citações rastreáveis (Fase 4B)."""

import asyncio
import time
from typing import cast

import streamlit as st

from ia_local import __version__
from ia_local.agents import QdrantContextProvider, ask_structured, create_technical_agent
from ia_local.config import get_settings
from ia_local.rag import QdrantRAGRetriever, SearchMode

st.set_page_config(
    page_title="IA Local — Procedimentos de Rede (RAG)",
    page_icon="⚡",
    layout="wide",
)


@st.cache_resource
def get_retriever() -> QdrantRAGRetriever:
    """Mantém instância única do recuperador Qdrant/LlamaIndex entre interações."""
    return QdrantRAGRetriever(get_settings())


def main() -> None:
    """Renderiza a interface de consulta técnica com filtros e inspeção de evidências."""
    settings = get_settings()
    retriever = get_retriever()
    filters_info = retriever.list_available_filters()

    st.title("⚡ IA Local — Assistente Técnico (Procedimentos de Rede)")
    st.caption(
        f"v{__version__} | Microsoft Agent Framework + LlamaIndex + Docling + Qdrant + "
        f"Ollama ({settings.llm_model} / {settings.embed_model})"
    )

    # --- Barra lateral: configurações de busca e filtros ---
    with st.sidebar:
        st.header("Configurações do RAG")
        st.metric("Chunks indexados no Qdrant", filters_info["total_chunks"])

        use_rag = st.toggle("Usar RAG (Qdrant)", value=True)
        mode_labels = {
            "hibrida": "Híbrida (Vetorial + BM25)",
            "vetorial": "Vetorial (Semântica bge-m3)",
            "lexical": "Lexical (Palavras-chave BM25)",
        }
        selected_mode = st.selectbox(
            "Modo de busca",
            options=list(mode_labels.keys()),
            format_func=lambda m: mode_labels[m],
            disabled=not use_rag,
        )

        submodulos = ["Todos", *filters_info["submodulos"]]
        selected_sub = st.selectbox(
            "Filtrar por Submódulo", options=submodulos, disabled=not use_rag
        )

        versoes = ["Todas", *filters_info["versoes"]]
        selected_ver = st.selectbox("Filtrar por Versão", options=versoes, disabled=not use_rag)

        top_k = st.slider(
            "Quantidade de trechos (Top-K)",
            min_value=1,
            max_value=10,
            value=settings.rag_top_k,
            disabled=not use_rag,
        )

        st.divider()
        st.markdown("**Serviços conectados**")
        st.code(
            f"LLM   : {settings.llm_model}\n"
            f"Embed : {settings.embed_model}\n"
            f"Qdrant: {settings.qdrant_collection}",
            language="text",
        )

    # --- Exemplos rápidos ---
    examples = [
        (
            "Quais são os objetivos e responsabilidades nos estudos pré-operacionais "
            "de integração no Submódulo 21.2?"
        ),
        "Qual é o prazo ou procedimento para estudos de comissionamento no Submódulo 21.3?",
        "Como funciona a programação de intervenções na Rede de Operação no Submódulo 6.5?",
    ]
    st.markdown("**Perguntas de exemplo:**")
    cols = st.columns(len(examples))
    for idx, (col, ex) in enumerate(zip(cols, examples, strict=True)):
        if col.button(f"Exemplo {idx + 1}", key=f"ex_{idx}", use_container_width=True):
            st.session_state["question_input"] = ex

    question = st.text_area(
        "Digite sua pergunta técnica:",
        key="question_input",
        height=90,
        placeholder="Ex.: Quais são os objetivos dos estudos pré-operacionais no Submódulo 21.2?",
    )

    if st.button("Consultar Assistente", type="primary", disabled=not question.strip()):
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
            )
            context_providers = [provider]

        agent = create_technical_agent(settings, context_providers=context_providers)

        with st.spinner("Consultando Qdrant e gerando resposta estruturada no Ollama..."):
            t0 = time.perf_counter()
            response = asyncio.run(ask_structured(question.strip(), agent=agent, settings=settings))
            elapsed = time.perf_counter() - t0

        # --- Métricas da resposta ---
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Confiança", response.nivel_confianca.upper())
        m2.metric("Requer doc. extra", "Sim" if response.requer_documentacao else "Não")
        m3.metric("Fontes citadas", len(response.referencias))
        m4.metric("Tempo de resposta", f"{elapsed:.2f} s")

        st.subheader("Resposta")
        st.write(response.resumo)

        if response.pontos_chave:
            st.subheader("Pontos-chave")
            for ponto in response.pontos_chave:
                st.markdown(f"- {ponto}")

        st.subheader("Referências citadas pelo agente")
        if response.referencias:
            st.dataframe(
                [ref.model_dump() for ref in response.referencias],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Nenhuma referência documental citada.")

        if provider is not None:
            chunks_title = (
                f"🔍 Trechos recuperados do Qdrant "
                f"({len(provider.last_chunks)} chunks — modo {mode_value})"
            )
            with st.expander(chunks_title, expanded=False):
                for i, chunk in enumerate(provider.last_chunks, start=1):
                    st.markdown(
                        f"**[{i}] Submódulo {chunk.submodulo} | Versão `{chunk.versao}` | "
                        f"Seção:** {chunk.secao} | **Página:** {chunk.pagina} | "
                        f"**Score:** `{chunk.score}`"
                    )
                    st.caption(chunk.documento)
                    st.text(chunk.texto)
                    st.divider()

        with st.expander("🧾 JSON estruturado bruto (contrato Pydantic)", expanded=False):
            st.code(response.model_dump_json(indent=2), language="json")


if __name__ == "__main__":
    main()
