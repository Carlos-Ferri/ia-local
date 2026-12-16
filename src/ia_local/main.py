"""Ponto de entrada CLI da aplicação (Fase 4A — MAF + RAG Qdrant/LlamaIndex/Docling)."""

import argparse
import asyncio

from ia_local import __version__
from ia_local.agents import QdrantContextProvider, ask_structured, create_technical_agent
from ia_local.config import get_settings
from ia_local.rag import QdrantRAGRetriever

DEFAULT_QUESTION = (
    "Quais são os objetivos e escopo dos estudos pré-operacionais de integração no Submódulo 21.2?"
)


def main() -> None:
    """Executa consulta estruturada via Microsoft Agent Framework (com ou sem RAG)."""
    parser = argparse.ArgumentParser(description="Assistente Técnico IA Local (MAF + RAG).")
    parser.add_argument("question", nargs="*", help="Pergunta técnica em português.")
    parser.add_argument("--no-rag", action="store_true", help="Desativa a busca no Qdrant.")
    parser.add_argument(
        "--mode",
        choices=["hibrida", "vetorial", "lexical"],
        default="hibrida",
        help="Modo de recuperação no RAG.",
    )
    parser.add_argument("--submodulo", type=str, default=None, help="Filtra por submódulo.")
    parser.add_argument("--versao", type=str, default=None, help="Filtra por versão.")
    args = parser.parse_args()

    settings = get_settings()
    question = " ".join(args.question).strip() or DEFAULT_QUESTION

    print(f"IA Local v{__version__} | env={settings.app_env}")
    print(
        f"Runtime : {settings.llm_base_url} "
        f"(LLM={settings.llm_model}, Embed={settings.embed_model})"
    )
    print(f"RAG     : {'DESATIVADO' if args.no_rag else f'Qdrant ({settings.qdrant_collection})'}")
    print(f"Pergunta: {question}\n")

    context_providers = None
    if not args.no_rag:
        retriever = QdrantRAGRetriever(settings)
        provider = QdrantContextProvider(
            retriever,
            top_k=settings.rag_top_k,
            submodulo=args.submodulo,
            versao=args.versao,
            mode=args.mode,
        )
        context_providers = [provider]

    agent = create_technical_agent(settings, context_providers=context_providers)
    response = asyncio.run(ask_structured(question, agent=agent, settings=settings))
    print(response.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
