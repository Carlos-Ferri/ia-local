"""Ponto de entrada mínimo da aplicação (Fase 0 — Fundação DevOps)."""

from ia_local import __version__
from ia_local.config import get_settings


def main() -> None:
    """Exibe status básico e configurações carregadas (sem expor segredos)."""
    settings = get_settings()
    print(f"IA Local v{__version__} | env={settings.app_env}")
    print(f"LLM endpoint : {settings.llm_base_url}")
    print(f"LLM model    : {settings.llm_model}")
    print(f"Embed model  : {settings.embed_model}")
    print(f"Qdrant URL   : {settings.qdrant_url}")


if __name__ == "__main__":
    main()
