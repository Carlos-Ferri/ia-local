#!/usr/bin/env bash
# Script idempotente de deploy/migração em qualquer servidor Linux (GPU ou CPU)
set -euo pipefail

MODE="${1:-dev}" # "dev" (build local) ou "prod" (pull do registry via compose.prod.yml)

echo "=== 1. Verificando pré-requisitos ==="
command -v docker >/dev/null 2>&1 || { echo "ERRO: Docker não encontrado."; exit 1; }
docker compose version >/dev/null 2>&1 || { echo "ERRO: Docker Compose plugin não encontrado."; exit 1; }

if [ ! -f .env ]; then
  echo "Arquivo .env não encontrado — criando a partir de .env.example..."
  cp .env.example .env
fi

COMPOSE_FILES=(-f docker-compose.yml)

if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  echo "GPU NVIDIA detectada — ativando docker/compose.gpu.yml"
  COMPOSE_FILES+=(-f docker/compose.gpu.yml)
else
  echo "Sem GPU NVIDIA detectada — executando em modo CPU"
fi

if [ "${MODE}" = "prod" ]; then
  echo "Modo PRODUÇÃO — usando docker/compose.prod.yml (imagem do Registry)"
  COMPOSE_FILES+=(-f docker/compose.prod.yml)
  docker compose "${COMPOSE_FILES[@]}" pull
  docker compose "${COMPOSE_FILES[@]}" up -d --wait ollama qdrant phoenix api streamlit
else
  echo "Modo DEV — construindo imagem localmente"
  docker compose "${COMPOSE_FILES[@]}" up -d --build --wait ollama qdrant phoenix api streamlit
fi

echo "=== 2. Garantindo modelos LLM e Embeddings no volume ollama_models ==="
bash scripts/pull_models.sh

echo "=== 3. Status final da stack ==="
docker compose "${COMPOSE_FILES[@]}" ps
echo "Deploy concluído com sucesso!"
