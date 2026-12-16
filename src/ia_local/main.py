"""Ponto de entrada CLI da aplicação (Fase 3 — Microsoft Agent Framework + Ollama)."""

import asyncio
import sys

from ia_local import __version__
from ia_local.agents import ask_structured
from ia_local.config import get_settings

DEFAULT_QUESTION = "O que é RAG e por que ele é importante para consultar normas técnicas?"


def main() -> None:
    """Executa uma consulta estruturada via Microsoft Agent Framework no Ollama."""
    settings = get_settings()
    question = " ".join(sys.argv[1:]).strip() or DEFAULT_QUESTION

    print(f"IA Local v{__version__} | env={settings.app_env}")
    print(f"Runtime : {settings.llm_base_url} (modelo: {settings.llm_model})")
    print(f"Pergunta: {question}\n")

    response = asyncio.run(ask_structured(question, settings=settings))
    print(response.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
