"""Configurações centralizadas da aplicação lidas via variáveis de ambiente (.env)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Parâmetros de ambiente para manter o código 100% portável entre servidores."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    log_level: str = "INFO"

    # Runtime LLM (padrão OpenAI-compatible: funciona com Ollama, vLLM, LM Studio ou Azure)
    llm_base_url: str = "http://ollama:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "qwen2.5:7b"
    embed_model: str = "bge-m3"
    ollama_base_url: str = "http://ollama:11434"

    # RAG (Qdrant + ingestão)
    qdrant_url: str = "http://qdrant:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "procedimentos_rede"
    rag_top_k: int = 5
    docs_dir: str = "data/raw"

    # Segurança (Fase 7 — Hardening)
    api_auth_key: str = ""
    max_question_chars: int = 4000

    # Observabilidade (Fase 5 — OpenTelemetry -> Arize Phoenix)
    observability_enabled: bool = True
    phoenix_collector_endpoint: str = "http://phoenix:6006/v1/traces"
    otel_service_name: str = "ia-local-rag-ons"


@lru_cache
def get_settings() -> Settings:
    """Retorna instância cacheada das configurações."""
    return Settings()
