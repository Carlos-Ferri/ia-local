# IA Local Portável

Projeto de IA Local construído de forma progressiva com foco em **portabilidade entre servidores**, **100% open source** e **padrão corporativo**:

- **Infraestrutura:** Ubuntu Linux (WSL2/VM) + Docker Engine + Docker Compose + GitHub Actions
- **Runtime LLM:** Ollama (API OpenAI-compatible)
- **RAG:** Docling + LlamaIndex + Qdrant
- **Agentes & Observabilidade:** Microsoft Agent Framework + OpenTelemetry + Arize Phoenix
- **Interface:** Streamlit (+ Open WebUI opcional)

## Comandos rápidos (no Ubuntu / WSL2)

```bash
cd /mnt/d/projeto-IA_Local

# Instalar dependências e rodar verificações locais (iguais às do CI)
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest -v

# Validar e subir Ollama (com GPU NVIDIA)
docker compose -f docker-compose.yml -f docker/compose.gpu.yml up -d ollama

# Baixar modelos configurados no .env (qwen2.5:7b + nomic-embed-text)
bash scripts/pull_models.sh

# Subir Open WebUI opcional (interface de chat em http://localhost:3000)
docker compose --profile webui -f docker-compose.yml -f docker/compose.gpu.yml up -d open-webui

# Rodar a aplicação
docker compose run --rm app
```
