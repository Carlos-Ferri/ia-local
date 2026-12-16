#!/usr/bin/env bash
set -euo pipefail

# Carrega variáveis do .env se existir na raiz do projeto
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

LLM_MODEL="${LLM_MODEL:-qwen2.5:7b}"
EMBED_MODEL="${EMBED_MODEL:-nomic-embed-text}"

echo "Verificando serviço Ollama..."
docker compose ps ollama

echo "Baixando modelo LLM: ${LLM_MODEL}"
docker compose exec -T ollama ollama pull "${LLM_MODEL}"

echo "Baixando modelo de Embeddings: ${EMBED_MODEL}"
docker compose exec -T ollama ollama pull "${EMBED_MODEL}"

echo "Modelos disponíveis no volume ollama_models:"
docker compose exec -T ollama ollama list
