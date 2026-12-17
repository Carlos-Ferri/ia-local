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

# Validar e subir Ollama (com GPU NVIDIA) + Qdrant
docker compose -f docker-compose.yml -f docker/compose.gpu.yml up -d ollama qdrant

# Baixar modelos configurados no .env (qwen2.5:7b + bge-m3)
bash scripts/pull_models.sh

# Ingerir PDFs de data/raw/ no Qdrant (Docling + LlamaIndex + bge-m3)
docker compose -f docker-compose.yml -f docker/compose.gpu.yml run --rm app \
  python -m ia_local.rag.ingest --recreate

# Consultar o agente Microsoft Agent Framework com RAG + citações JSON
docker compose -f docker-compose.yml -f docker/compose.gpu.yml run --rm app \
  python -m ia_local.main "Quais são os objetivos do Submódulo 21.2?"

# Subir observabilidade Arize Phoenix (http://localhost:8081), API (http://localhost:8000/docs) e Streamlit (http://localhost:8501)
docker compose -f docker-compose.yml -f docker/compose.gpu.yml up -d --build phoenix api streamlit

# Executar bateria de avaliação RAG v5 (Hit@K, MRR, cobertura e latência + traces no Phoenix)
docker compose -f docker-compose.yml -f docker/compose.gpu.yml run --rm app \
  python -m ia_local.eval.runner --output /tmp/eval_report.json

# Subir Open WebUI conectado à API RAG ("ia-local-rag-ons" e "ia-local-agentic-ons" em http://localhost:3000)
docker compose --profile webui -f docker-compose.yml -f docker/compose.gpu.yml up -d open-webui

# Deploy / migração automatizada em outro servidor Linux (veja docs/MIGRACAO_SERVIDOR.md)
bash scripts/deploy_server.sh prod
bash scripts/backup_volumes.sh ./backups/migracao
```
