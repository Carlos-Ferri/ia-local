# ⚡ IA Local Portável — RAG Corporativo & Agentes (100% Open Source)

[![CI](https://github.com/Carlos-Ferri/ia-local/actions/workflows/ci.yml/badge.svg)](https://github.com/Carlos-Ferri/ia-local/actions/workflows/ci.yml)
[![CD](https://github.com/Carlos-Ferri/ia-local/actions/workflows/cd.yml/badge.svg)](https://github.com/Carlos-Ferri/ia-local/actions/workflows/cd.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![Microsoft Agent Framework](https://img.shields.io/badge/Microsoft-Agent%20Framework-0078D4?logo=microsoft&logoColor=white)

Plataforma completa de **IA Local com RAG (Retrieval-Augmented Generation) e Agentes**, construída de forma progressiva com foco em **portabilidade entre servidores Linux**, **100% tecnologias open source**, **observabilidade corporativa** e **hardening de segurança (DevSecOps)**.

O projeto foi validado na prática sobre documentos técnicos reais em português (**Procedimentos de Rede do ONS**), garantindo respostas claras com **rastreabilidade de documento, submódulo, versão, seção e página** — sem enviar nenhum dado para APIs externas.

---

## Sumário

1. [Visão Geral da Arquitetura](#1-visão-geral-da-arquitetura)
2. [Camada de IA e RAG](#2-camada-de-ia-e-rag)
3. [Camada de Infraestrutura e DevOps](#3-camada-de-infraestrutura-e-devops)
4. [Camada de Segurança (DevSecOps)](#4-camada-de-segurança-devsecops)
5. [Passo a Passo do que foi Implementado (Fases 0 a 7)](#5-passo-a-passo-do-que-foi-implementado-fases-0-a-7)
6. [Estrutura do Repositório](#6-estrutura-do-repositório)
7. [Configuração (`.env`)](#7-configuração-env)
8. [Guia de Uso (Passo a Passo)](#8-guia-de-uso-passo-a-passo)
9. [Testes, CI/CD e Releases (GHCR)](#9-testes-cicd-e-releases-ghcr)
10. [Migração para Outro Servidor e Segurança](#10-migração-para-outro-servidor-e-segurança)

---

## 1. Visão Geral da Arquitetura

A solução separa rigorosamente **Código/Infraestrutura (Git)**, **Configurações (`.env`)** e **Dados Persistentes (Volumes Docker)**, permitindo mover todo o ambiente de uma máquina local (WSL2/VM) para um servidor corporativo ou nuvem com `git clone` + `.env` + `docker compose up -d`.

```mermaid
flowchart TD
    subgraph ACCESS["Acesso Seguro (Web / Mobile / Automações)"]
        TS["Tailscale Serve (HTTPS privado / tailnet only)"]
        CADDY["Caddy Reverse Proxy (HTTPS TLS 1.3 opcional)"]
        AUTO["Fluxos Automatizados (n8n / Power Automate / Scripts)"]
    end

    subgraph HOST["Servidor Linux / WSL2 — Rede Privada Docker (ia-local-net)"]
        WEBUI["Open WebUI (:3000) — Login obrigatório"]
        ST["Streamlit (:8501) — UI de filtros e busca"]
        API["API FastAPI OpenAI-compatible (:8000) — Bearer Auth"]

        subgraph AI["Backend Python (Microsoft Agent Framework)"]
            RAG_AGENT["ia-local-rag-ons (QdrantContextProvider)"]
            TOOL_AGENT["ia-local-agentic-ons (Tools autônomas)"]
            INGEST["Pipeline de Ingestão (Docling + LlamaIndex)"]
        end

        QDRANT["Qdrant (:6333) — Vetores + Metadados"]
        OLLAMA["Ollama (:11434) — qwen2.5:7b (16k ctx) + bge-m3 (GPU)"]
        PHOENIX["Arize Phoenix (:8081) — OpenTelemetry OTLP"]

        TS --> WEBUI
        CADDY --> WEBUI
        WEBUI --> API
        AUTO --> API
        API --> RAG_AGENT
        API --> TOOL_AGENT
        ST --> RAG_AGENT

        RAG_AGENT --> QDRANT
        TOOL_AGENT --> QDRANT
        INGEST --> QDRANT
        RAG_AGENT --> OLLAMA
        TOOL_AGENT --> OLLAMA
        INGEST --> OLLAMA

        API -.->|"OTLP Traces"| PHOENIX
        ST -.->|"OTLP Traces"| PHOENIX
    end

    subgraph VOL["Volumes Persistentes (Fora dos Containers e do Git)"]
        V1["ollama_models"]
        V2["qdrant_data"]
        V3["phoenix_data"]
        V4["open_webui_data"]
        V5["data/raw (PDFs :ro)"]
    end

    OLLAMA --- V1
    QDRANT --- V2
    PHOENIX --- V3
    WEBUI --- V4
    INGEST --- V5
```

---

## 2. Camada de IA e RAG

Cada componente foi escolhido por ser **open source**, ter papel bem definido e evitar reinvenção de roda:

| Camada | Tecnologia | Licença | Função no Projeto |
| :--- | :--- | :--- | :--- |
| **Runtime LLM** | **Ollama** | MIT | Executa modelos locais via API OpenAI-compatible (`/v1/*`) com aceleração NVIDIA CUDA (`OLLAMA_CONTEXT_LENGTH=16384`). |
| **Modelo de Linguagem** | **`qwen2.5:7b`** | Apache 2.0 | Interpretação de perguntas, síntese clara em português, saídas JSON estruturadas e *function calling*. |
| **Modelo de Embeddings** | **`bge-m3`** | MIT | Modelo multilíngue (excelente em PT-BR, até 8.192 tokens, 1.024 dimensões) que converte trechos e consultas em vetores semânticos. |
| **Parsing e Chunking** | **Docling** (`HybridChunker`) | MIT | Converte PDFs preservando hierarquia de **seções/títulos** e **número de página** (`prov.page_no`), com PyTorch CPU leve no container `app`. |
| **Motor de RAG** | **LlamaIndex** + **BM25 (`rank-bm25`)** | MIT | Indexação no Qdrant, busca **vetorial**, busca **lexical (BM25)** (preservando códigos como `21.2` e `7.8`), fusão híbrida via **Reciprocal Rank Fusion (RRF)** e filtros por metadados. |
| **Banco Vetorial** | **Qdrant** | Apache 2.0 | Armazena vetores e payloads estruturados (`documento`, `modulo`, `submodulo`, `versao`, `secao`, `pagina`). |
| **Orquestração de Agentes** | **Microsoft Agent Framework** (`agent-framework-core`) | MIT | Padrão corporativo com `ContextProvider`, `Tools` tipadas, contratos Pydantic e **OpenTelemetry** nativo. |
| **Observabilidade IA** | **Arize Phoenix** (OTLP) | Open Source | Recebe traces OpenTelemetry em tempo real de cada consulta (`rag.retrieve`, `tool.*`, `api.run_rag_query`, `eval.case`). |

### Dois Agentes Disponíveis na API (`/v1/models`) e no Open WebUI

- **`ia-local-rag-ons` (RAG Automático — padrão para o dia a dia):**  
  Usa o `QdrantContextProvider` do Microsoft Agent Framework para executar 1 busca híbrida automática (`bge-m3` + BM25 + RRF) antes de invocar o `qwen2.5:7b`, retornando uma resposta sintetizada e clara com rodapé de fontes (`Submódulo`, `Versão`, `Páginas`).
- **`ia-local-agentic-ons` (Agentic RAG com Tools):**  
  Fornece ao agente ferramentas tipadas somente leitura (`listar_submodulos_disponiveis` e `buscar_procedimentos_rede`) para que o modelo decida autonomamente quando listar a base, filtrar submódulos ou fazer múltiplas buscas comparativas.

---

## 3. Camada de Infraestrutura e DevOps

- **Sistema Operacional de Referência:** Linux (**Ubuntu 24.04 LTS** via WSL2 ou VM dedicada) + **Docker Engine** + **Docker Compose v2** + **NVIDIA Container Toolkit** (100% GPU validada em RTX 3060 12 GB — `qwen2.5:7b` + `bge-m3` consomem ~6,3 GB de VRAM juntos).
- **Gerenciamento de Dependências Python:** **`uv`** (`pyproject.toml` + `uv.lock`) com índice explícito `pytorch-cpu` para o Docling no container `app`, mantendo a imagem leve e builds 100% reproduzíveis.
- **Composição Modular de Infraestrutura:**
  - `docker-compose.yml`: definição base (rede privada `ia-local-net`, *healthchecks*, volumes nomeados, serviços `ollama`, `qdrant`, `phoenix`, `api`, `streamlit`, `app` e `open-webui` sob `--profile webui`).
  - `docker/compose.gpu.yml`: override para servidores com GPU NVIDIA.
  - `docker/compose.prod.yml`: override de produção blindado (imagens imutáveis do GHCR, portas internas fechadas, autenticação obrigatória e Reverse Proxy Caddy HTTPS sob `--profile proxy`).
  - `docker/compose.tailscale.yml`: override de acesso remoto privado expondo **somente o Open WebUI** via HTTPS `tailnet only`.
- **Pipeline Fina e Portável (CI/CD):**
  - `.github/workflows/ci.yml`: executa `ruff check`, `ruff format --check`, `pytest` (35 testes unitários sem depender de GPU), validação de todas as combinações do Compose, `docker build`, **Trivy** e **Gitleaks**.
  - `.github/workflows/cd.yml`: publica imagens versionadas no **GitHub Container Registry (`ghcr.io/carlos-ferri/ia-local`)** a cada tag semântica (`v*`).
  - Por usar comandos padrão (`uv`, `docker`), a migração futura da pipeline para **GitLab CI** ou **Azure DevOps** exige apenas traduzir o wrapper YAML.

---

## 4. Camada de Segurança (DevSecOps)

> Detalhes completos e checklist LGPD em [docs/SEGURANCA.md](docs/SEGURANCA.md).

- **Isolamento total de dados sensíveis:** `data/raw/` (PDFs), `.env` (chaves) e volumes Docker (`qdrant_data`, `ollama_models`, `open_webui_data`, `phoenix_data`) **nunca** entram no Git nem na imagem Docker (bloqueados em `.gitignore` e `.dockerignore`).
- **Autenticação na API (`API_AUTH_KEY`):** todas as rotas `/v1/*` e `/ask` exigem `Authorization: Bearer <API_AUTH_KEY>` validado com `hmac.compare_digest`. Em `APP_ENV=production`, opera em modo ***fail-closed*** (recusa com `HTTP 503` se a chave não estiver definida) e desativa `/docs`, `/redoc` e `/openapi.json`.
- **Proteção contra abuso de entrada:** limite `MAX_QUESTION_CHARS` (`HTTP 413`).
- **Autenticação nos serviços de suporte:** `QDRANT_API_KEY` suportada no cliente e obrigatória em `compose.prod.yml`; Open WebUI com `WEBUI_AUTH=true` e `ENABLE_SIGNUP=false`; Phoenix com `PHOENIX_ENABLE_AUTH=true` em produção.
- **Zero portas internas expostas em produção:** `compose.prod.yml` remove (`ports: !reset []`) a exposição externa de `ollama`, `qdrant`, `phoenix`, `api`, `streamlit` e `open-webui`.
- **Acesso remoto seguro:**
  - **Privado (pessoal/equipe fechada):** **Tailscale Serve** (`docker/compose.tailscale.yml`) — zero portas abertas no roteador/firewall, certificado HTTPS automático, visível apenas para dispositivos autenticados na sua tailnet.
  - **Corporativo (domínio público/interno):** **Caddy** (`docker/Caddyfile`) com TLS 1.3 automático e cabeçalhos `HSTS`, `X-Content-Type-Options: nosniff` e `X-Frame-Options: DENY`.
- **Menor privilégio:** container executa com usuário não-root (`appuser`), PDFs montados como somente leitura (`:ro`) e todas as *Tools* do agente são **somente leitura**.
- **DevSecOps no CI:** **Gitleaks** (detecção de vazamento de segredos) e **Trivy** (scan de CVEs `CRITICAL`/`HIGH` na imagem Docker).

---

## 5. Passo a Passo do que foi Implementado (Fases 0 a 7)

| Fase | Entrega Principal | Resultado Validado |
| :--- | :--- | :--- |
| **Fase 0 — Fundação DevOps** | Ubuntu 24.04 WSL2 + Docker Engine + NVIDIA Container Toolkit + `uv` + `Dockerfile` + `compose.yml` + GitHub Actions CI | RTX 3060 validada dentro do Docker; CI rodando lint, testes e build na nuvem |
| **Fase 1 — Runtime LLM** | Container `ollama` + volume `ollama_models` + `compose.gpu.yml` + `scripts/pull_models.sh` | `qwen2.5:7b` (100% GPU, 16k ctx) e embeddings validados via API OpenAI-compatible |
| **Fase 2 — Chat Exploratório** | Container `open-webui` sob `--profile webui` conectado ao Ollama | Interface web operacional em `http://localhost:3000` |
| **Fase 3 — Backend + MAF** | SDK oficial **Microsoft Agent Framework** (`agent-framework-core` + `agent-framework-openai`) + schemas Pydantic | Comunicação container-to-container (`app` → `ollama`) com JSON estruturado validado |
| **Fase 4A — Motor RAG Corporativo** | Container `qdrant` + `Docling` + `LlamaIndex` + `bge-m3` + `QdrantContextProvider` | 6 PDFs piloto do ONS (**337 chunks**) indexados com citações exatas de Submódulo, Versão, Seção e Página |
| **Fase 4B — Busca Híbrida + Streamlit** | Busca híbrida (**Vetorial + BM25 + RRF**), filtros dinâmicos, modo resposta clara sintetizada e container **Streamlit** | Interface em `http://localhost:8501` com alternância de modo de busca e filtros |
| **Fase 4C — API Gateway (FastAPI)** | API OpenAI-compatible (`/v1/models`, `/v1/chat/completions` com SSE, `/ask`) desacoplando frontends e automações | Open WebUI conectado em `http://api:8000/v1` exibindo `ia-local-rag-ons` |
| **Fase 5 — Avaliação v5 + Observabilidade** | Container **Arize Phoenix** (OpenTelemetry OTLP) + dataset curado (`dataset_ons.json`) + runner de métricas | **100% Hit@5**, **MRR 1.000**, **100% cobertura**, **6,38 s** de latência média e traces ao vivo em `http://localhost:8081` |
| **Fase 6 — Agentes Avançados & Migração** | Agentic RAG com Tools no MAF (`ia-local-agentic-ons`), CD no GHCR (`v1.0.0`), `compose.prod.yml`, `deploy_server.sh`, `backup_volumes.sh` e guia de migração | Agente autônomo testado ao vivo e imagem versionada publicada no GHCR |
| **Fase 7 — Hardening & Acesso Web Privado** | Bearer Auth *fail-closed* (`API_AUTH_KEY`), `QDRANT_API_KEY`, Caddy HTTPS, **Tailscale Serve** (só Open WebUI), Gitleaks + Trivy no CI e release `v1.1.0` | **35/35 testes** passando, API bloqueando sem chave (`401`), acesso HTTPS pelo celular via Tailscale |

---

## 6. Estrutura do Repositório

```text
ia-local/
├── .github/workflows/
│   ├── ci.yml                      # Lint (ruff), 35 testes (pytest), Compose, Docker build, Trivy e Gitleaks
│   └── cd.yml                      # Publicação automática de imagens versionadas no GHCR (tags v*)
├── docker/
│   ├── Dockerfile                  # Imagem Python 3.12 + uv (usuário não-root appuser, PyTorch CPU)
│   ├── compose.gpu.yml             # Override para GPU NVIDIA
│   ├── compose.prod.yml            # Override de produção blindado (GHCR, portas fechadas, Caddy HTTPS)
│   ├── compose.tailscale.yml       # Override de acesso remoto privado via Tailscale (somente Open WebUI)
│   ├── tailscale-serve.json        # Regra HTTPS do Tailscale Serve -> http://open-webui:8080
│   └── Caddyfile                   # Configuração TLS 1.3 + headers de segurança para produção
├── docs/
│   ├── MIGRACAO_SERVIDOR.md        # Passo a passo de deploy em outro servidor (online, air-gapped e rollback)
│   └── SEGURANCA.md                # Guia corporativo de segurança, LGPD e exposição web
├── scripts/
│   ├── pull_models.sh              # Baixa modelos LLM e Embeddings configurados no .env
│   ├── deploy_server.sh            # Deploy idempotente em qualquer servidor Linux (auto-detecta GPU/CPU)
│   └── backup_volumes.sh           # Backup comprimido (.tar.gz) dos volumes Docker para migração
├── src/ia_local/
│   ├── config.py                   # Configurações centralizadas via pydantic-settings (.env)
│   ├── main.py                     # CLI de consulta rápida (com ou sem RAG)
│   ├── core/
│   │   └── observability.py        # Setup OpenTelemetry OTLP -> Arize Phoenix
│   ├── rag/
│   │   ├── metadata.py             # Extração automática de módulo, submódulo e versão dos PDFs do ONS
│   │   ├── ingest.py               # Pipeline Docling (HybridChunker) + LlamaIndex + bge-m3 -> Qdrant
│   │   ├── hybrid.py               # Tokenização PT-BR, BM25 e Reciprocal Rank Fusion (RRF)
│   │   └── retriever.py            # Recuperador vetorial, lexical, híbrido e filtros dinâmicos
│   ├── agents/
│   │   ├── schemas.py              # Contratos Pydantic (TechnicalResponse, Citation)
│   │   ├── rag_provider.py         # QdrantContextProvider integrado ao Microsoft Agent Framework
│   │   ├── tools.py                # Tools tipadas somente leitura para Agentic RAG
│   │   └── assistant.py            # Fábricas dos agentes MAF (resposta clara, JSON estruturado e agentic)
│   ├── api/
│   │   └── server.py               # Gateway FastAPI OpenAI-compatible (/v1/*, /ask, /health) com Bearer Auth
│   ├── eval/
│   │   ├── metrics.py              # Métricas puras (Hit@K, MRR, cobertura de termos)
│   │   └── runner.py               # Bateria automatizada de avaliação RAG v5
│   └── ui/
│       └── app.py                  # Interface web Streamlit
├── tests/
│   ├── unit/                       # 35 testes unitários (sem dependência de GPU/rede)
│   └── eval/dataset_ons.json       # Dataset curado de avaliação sobre os Procedimentos de Rede
├── docker-compose.yml              # Orquestração principal dos serviços, volumes e rede ia-local-net
├── pyproject.toml                  # Dependências Python, índice pytorch-cpu, ruff e pytest
├── uv.lock                         # Trava exata de versões (reprodutibilidade)
└── .env.example                    # Modelo documentado de variáveis de ambiente
```

---

## 7. Configuração (`.env`)

Copie `.env.example` para `.env` (nunca versione `.env` no Git). Principais variáveis:

| Variável | Padrão | Descrição |
| :--- | :--- | :--- |
| `APP_ENV` | `development` | `development` ou `production` (em produção, exige `API_AUTH_KEY` e oculta Swagger `/docs`). |
| `LLM_BASE_URL` | `http://ollama:11434/v1` | Endpoint OpenAI-compatible (troque para `vLLM`, `LM Studio` ou `Azure OpenAI` sem mudar código). |
| `LLM_MODEL` | `qwen2.5:7b` | Modelo LLM principal. |
| `EMBED_MODEL` | `bge-m3` | Modelo de embeddings multilíngue. |
| `OLLAMA_CONTEXT_LENGTH` | `16384` | Janela de contexto do Ollama (em tokens). |
| `QDRANT_URL` / `QDRANT_COLLECTION` | `http://qdrant:6333` / `procedimentos_rede` | Conexão e coleção do banco vetorial. |
| `API_AUTH_KEY` | *(vazio em dev)* | Chave Bearer obrigatória em produção (`openssl rand -hex 32`). |
| `QDRANT_API_KEY` | *(vazio em dev)* | Chave de API do Qdrant (obrigatória em `compose.prod.yml`). |
| `OPEN_WEBUI_AUTH` / `OPEN_WEBUI_ENABLE_SIGNUP` | `false` / `false` | Em produção/web: `true` e `false` (após criar a conta Admin). |
| `OBSERVABILITY_ENABLED` | `true` | Ativa envio de spans OpenTelemetry para `PHOENIX_COLLECTOR_ENDPOINT`. |
| `TS_HOSTNAME` / `TS_AUTHKEY` | `ia-local-chat` / *(vazio)* | Hostname e chave de autenticação do container Tailscale. |

---

## 8. Guia de Uso (Passo a Passo)

### Pré-requisitos
- Linux (ou Windows com **WSL2 Ubuntu 24.04**)
- **Docker Engine** + **Docker Compose v2** (+ **NVIDIA Container Toolkit** se houver GPU)
- **`uv`** (opcional no host, apenas para rodar testes/lint fora do container)

### 1. Subir a infraestrutura e baixar os modelos
```bash
cp .env.example .env

# Subir stack principal (com GPU NVIDIA; omita compose.gpu.yml se for só CPU)
docker compose -f docker-compose.yml -f docker/compose.gpu.yml up -d --build ollama qdrant phoenix api streamlit

# Baixar qwen2.5:7b e bge-m3 para o volume persistente ollama_models
bash scripts/pull_models.sh
```

### 2. Ingerir documentos PDF no Qdrant
Coloque seus PDFs em `data/raw/` (suporta subpastas recursivamente) e execute:

```bash
docker compose -f docker-compose.yml -f docker/compose.gpu.yml run --rm app \
  python -m ia_local.rag.ingest --recreate
```

### 3. Subir o Open WebUI (local ou com acesso remoto privado via Tailscale)
```bash
# Local (http://localhost:3000)
docker compose --profile webui -f docker-compose.yml -f docker/compose.gpu.yml up -d open-webui

# Com acesso remoto privado HTTPS via Tailscale (defina TS_AUTHKEY no .env)
docker compose --profile webui --profile tailscale \
  -f docker-compose.yml -f docker/compose.gpu.yml -f docker/compose.tailscale.yml up -d
```

### 4. Endereços dos Serviços Locais

| Serviço | URL Local | Uso |
| :--- | :--- | :--- |
| **Open WebUI** | `http://localhost:3000` | Chat principal (`ia-local-rag-ons` e `ia-local-agentic-ons`) |
| **Streamlit** | `http://localhost:8501` | Interface com filtros por Submódulo/Versão e modo de busca |
| **API FastAPI (Swagger)** | `http://localhost:8000/docs` | Gateway OpenAI-compatible (`/v1/chat/completions`) e `/ask` |
| **Arize Phoenix** | `http://localhost:8081` | Observabilidade OpenTelemetry (traces de RAG, Tools e LLM) |
| **Qdrant Dashboard** | `http://localhost:6333/dashboard` | Inspeção dos vetores e metadados indexados |

### 5. Exemplo de Chamada Automatizada à API (`/ask`)
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer SEU_API_AUTH_KEY" \
  -d '{
    "question": "Quais são os objetivos do Submódulo 21.2?",
    "mode": "hibrida",
    "submodulo": "21.2",
    "structured": true
  }'
```

### 6. Rodar a Bateria de Avaliação RAG v5
```bash
docker compose -f docker-compose.yml -f docker/compose.gpu.yml run --rm app \
  python -m ia_local.eval.runner --output /tmp/eval_report.json
```

---

## 9. Testes, CI/CD e Releases (GHCR)

### Rodar localmente exatamente o que o CI executa
```bash
uv sync
uv run ruff check .
uv run ruff format --check .
OBSERVABILITY_ENABLED=false uv run pytest -v
```

### Publicar nova versão imutável no GHCR
```bash
git tag -a v1.2.0 -m "Release v1.2.0"
git push origin v1.2.0
```
O workflow [cd.yml](.github/workflows/cd.yml) constrói e publica automaticamente `ghcr.io/carlos-ferri/ia-local:1.2.0` e `:latest`.

---

## 10. Migração para Outro Servidor e Segurança

- **Migração de servidor (online, *air-gapped* / offline e rollback):** consulte [docs/MIGRACAO_SERVIDOR.md](docs/MIGRACAO_SERVIDOR.md).
- **Segurança corporativa, LGPD, Tailscale e Caddy HTTPS:** consulte [docs/SEGURANCA.md](docs/SEGURANCA.md).
