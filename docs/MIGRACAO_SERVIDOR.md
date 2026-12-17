# Guia de Migração e Deploy em Outro Servidor

Este guia descreve como mover todo o ecossistema **IA Local** (Ollama + Qdrant + Arize Phoenix + API FastAPI + Microsoft Agent Framework + Streamlit + Open WebUI) para outro servidor Linux — seja on-premise, VM corporativa ou nuvem.

---

## 1. Pré-requisitos no servidor de destino

- Linux (Ubuntu 22.04/24.04, Debian ou RHEL)
- `Docker Engine` + `Docker Compose v2`
- *(Opcional, se o servidor tiver GPU NVIDIA)*: `NVIDIA Container Toolkit`

---

## 2. Deploy padrão (servidor com acesso à internet / Registry)

```bash
# 1. Clonar o repositório
git clone https://github.com/Carlos-Ferri/ia-local.git
cd ia-local

# 2. Criar e ajustar o .env do novo servidor
cp .env.example .env
# (Edite .env para definir APP_IMAGE, LLM_MODEL maior se houver mais VRAM, portas etc.)

# 3. Subir toda a stack (detecta GPU ou CPU automaticamente e baixa os modelos)
bash scripts/deploy_server.sh prod
```

### Ingerir documentos no novo servidor
Copie os PDFs para `./data/raw/` e execute:

```bash
docker compose run --rm app python -m ia_local.rag.ingest --recreate
```

*(Ou restaure o backup do volume `qdrant_data` gerado por `scripts/backup_volumes.sh`.)*

---

## 3. Cenário corporativo sem internet (*Air-Gapped* / Rede Restrita)

1. **Na máquina de origem (com internet):**
   ```bash
   # Exportar volumes de dados e modelos já baixados
   bash scripts/backup_volumes.sh ./backups/migracao --include-models

   # Exportar imagens Docker em arquivo único .tar
   docker save -o ./backups/migracao/imagens.tar \
     ia-local-app:dev \
     ollama/ollama:latest \
     qdrant/qdrant:v1.13.6 \
     arizephoenix/phoenix:latest
   ```
2. **No servidor de destino (offline):**
   ```bash
   docker load -i ./backups/migracao/imagens.tar
   docker compose -f docker-compose.yml -f docker/compose.gpu.yml up -d
   ```

---

## 4. Atualização e Rollback em segundos

- **Publicar nova versão:** crie uma tag Git (`git tag v1.0.0 && git push origin v1.0.0`) — o workflow `.github/workflows/cd.yml` gera e publica `ghcr.io/carlos-ferri/ia-local:1.0.0`.
- **Atualizar servidor:** altere `APP_IMAGE=ghcr.io/carlos-ferri/ia-local:1.0.0` no `.env` e rode `bash scripts/deploy_server.sh prod`.
- **Rollback instantâneo:** volte `APP_IMAGE` para a tag anterior (ex.: `0.9.0`) e rode `docker compose -f docker-compose.yml -f docker/compose.prod.yml up -d api streamlit`. Os dados nos volumes (`qdrant_data`, `ollama_models`, `phoenix_data`) permanecem intactos.
