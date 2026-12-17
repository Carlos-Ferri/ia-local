#!/usr/bin/env bash
# Faz backup comprimido dos volumes Docker para migração de servidor ou restauração
set -euo pipefail

BACKUP_DIR="${1:-./backups/$(date +%Y%m%d_%H%M%S)}"
INCLUDE_MODELS="${2:-}"

mkdir -p "${BACKUP_DIR}"

PROJECT_PREFIX="$(basename "$(pwd)" | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9_-]/_/g')"
VOLUMES=("qdrant_data" "phoenix_data" "open_webui_data")

if [ "${INCLUDE_MODELS}" = "--include-models" ]; then
  VOLUMES+=("ollama_models")
fi

for vol in "${VOLUMES[@]}"; do
  FULL_VOL="${PROJECT_PREFIX}_${vol}"
  if docker volume inspect "${FULL_VOL}" >/dev/null 2>&1; then
    echo "Exportando volume ${FULL_VOL} -> ${BACKUP_DIR}/${vol}.tar.gz"
    docker run --rm \
      -v "${FULL_VOL}:/source:ro" \
      -v "$(cd "${BACKUP_DIR}" && pwd):/backup" \
      alpine:3.20 tar -czf "/backup/${vol}.tar.gz" -C /source .
  else
    echo "Pulando ${FULL_VOL} (volume ainda não existe)"
  fi
done

echo "Backup concluído em: ${BACKUP_DIR}"
