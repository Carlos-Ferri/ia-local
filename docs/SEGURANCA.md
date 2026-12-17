# Guia de Segurança Corporativa e Dados Sensíveis (DevSecOps)

Este documento resume os controles de segurança implementados no projeto **IA Local** e o checklist obrigatório antes de ingerir **dados sensíveis/confidenciais** ou publicar o chat para **acesso online**.

---

## 1. Garantia sobre o que vai (e o que NUNCA vai) para o GitHub / GHCR

- **Vai para o Git / GHCR:** apenas código-fonte Python, `Dockerfile`, `docker-compose.yml` e testes unitários com dados fictícios.
- **NUNCA sai da sua máquina / servidor:**
  - `data/raw/` (PDFs e documentos) — bloqueado em `.gitignore` e `.dockerignore`.
  - `.env` (chaves e senhas) — bloqueado em `.gitignore` e `.dockerignore`.
  - Volumes Docker (`qdrant_data`, `ollama_models`, `open_webui_data`, `phoenix_data`).
- **Ação recomendada:** mantenha o repositório Git e o pacote no GHCR como **Private** se incluir regras ou prompts internos da empresa.

---

## 2. Controles implementados no código e infraestrutura

1. **Autenticação Bearer Token na API FastAPI (`API_AUTH_KEY`):**
   - Todas as rotas `/v1/*` e `/ask` validam `Authorization: Bearer <API_AUTH_KEY>` com `hmac.compare_digest` (proteção contra *timing attacks*).
   - **Modo *fail-closed* em produção:** se `APP_ENV=production` e `API_AUTH_KEY` estiver vazio, a API recusa requisições (`503`).
   - `/docs`, `/redoc` e `/openapi.json` são **desativados automaticamente** em produção.
2. **Limite de tamanho de entrada:** `MAX_QUESTION_CHARS` (padrão `4000`) protege contra payloads abusivos (`HTTP 413`).
3. **Banco vetorial autenticado (`QDRANT_API_KEY`):** em `compose.prod.yml`, o Qdrant exige `QDRANT__SERVICE__API_KEY` e **não expõe porta externa**.
4. **Isolamento de rede (`compose.prod.yml`):** `ollama`, `qdrant`, `phoenix`, `api` e `streamlit` têm suas portas externas removidas (`ports: !reset []`), comunicando-se apenas na rede privada `ia-local-net`.
5. **Open WebUI protegido:** em produção, `WEBUI_AUTH=true` e `ENABLE_SIGNUP=false` (somente administradores criam contas; suporta SSO via Microsoft Entra ID / OAuth2).
6. **Reverse Proxy HTTPS (`docker/Caddyfile`):** TLS 1.3 automático com cabeçalhos `HSTS`, `X-Content-Type-Options: nosniff` e `X-Frame-Options: DENY`.
7. **Princípio do menor privilégio em agentes:** todas as *Tools* do Microsoft Agent Framework são **somente leitura** e o container roda como usuário não-root (`appuser`).
8. **DevSecOps no CI (`.github/workflows/ci.yml`):**
   - **Gitleaks** bloqueia vazamento acidental de senhas/chaves no Git.
   - **Trivy** escaneia a imagem Docker em busca de vulnerabilidades `CRITICAL`/`HIGH`.

---

## 3. Como publicar o chat para acesso online com segurança

### Opção A (Recomendada — já configurada em `docker/compose.tailscale.yml`, zero portas abertas)
O container **Tailscale** conecta o Open WebUI à sua rede privada (*tailnet*) com **HTTPS automático** (`https://ia-local-chat.<sua-tailnet>.ts.net`), expondo **somente o Open WebUI** (Ollama, Qdrant, Phoenix e API continuam 100% invisíveis):

1. Crie uma conta gratuita em https://tailscale.com e instale o app **Tailscale** no seu celular/notebook.
2. Ative **MagicDNS** e **HTTPS Certificates** em https://login.tailscale.com/admin/dns.
3. Gere uma chave **Auth Key** em https://login.tailscale.com/admin/settings/keys (marque *Reusable* se quiser reutilizar) e cole em `TS_AUTHKEY=` no seu `.env`.
4. Suba o container Tailscale:
   ```bash
   docker compose --profile webui --profile tailscale \
     -f docker-compose.yml -f docker/compose.gpu.yml -f docker/compose.tailscale.yml up -d
   ```
5. Depois de criar sua conta de Administrador no Open WebUI, altere `OPEN_WEBUI_ENABLE_SIGNUP=false` no `.env` e reinicie o `open-webui` para bloquear novos cadastros.

### Opção B (Publicação corporativa com domínio HTTPS via Caddy)
1. Gere chaves fortes no servidor (32 bytes aleatórios):
   ```bash
   openssl rand -hex 32   # use para API_AUTH_KEY
   openssl rand -hex 32   # use para QDRANT_API_KEY
   ```
2. Preencha `.env` com `API_AUTH_KEY`, `QDRANT_API_KEY` e `CHAT_DOMAIN=chat.suaempresa.com.br`.
3. Suba no modo produção blindado:
   ```bash
   docker compose --profile webui --profile proxy \
     -f docker-compose.yml -f docker/compose.gpu.yml -f docker/compose.prod.yml up -d
   ```

---

## 4. Checklist adicional para dados confidenciais / LGPD

- [ ] Disco do servidor Linux criptografado (*encryption at-rest*, ex.: LUKS ou disco criptografado corporativo).
- [ ] Acesso ao **Arize Phoenix** restrito à rede administrativa (pois traces registram perguntas e respostas) ou `OBSERVABILITY_ENABLED=false` em ambientes com dados sigilosos sem mascaramento de PII.
- [ ] Backups (`scripts/backup_volumes.sh`) armazenados em local criptografado com controle de acesso.
- [ ] Rotação periódica de `API_AUTH_KEY` e `QDRANT_API_KEY`.
