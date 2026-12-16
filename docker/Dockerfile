# syntax=docker/dockerfile:1
FROM python:3.12-slim

# Copia o binário oficial do uv para builds rápidos e 100% reproduzíveis
COPY --from=ghcr.io/astral-sh/uv:0.13.16 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_CACHE=1 \
    UV_LINK_MODE=copy \
    UV_CONCURRENT_INSTALLS=2

WORKDIR /app

# 1. Instala dependências primeiro (aproveita cache de camadas do Docker)
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# 2. Copia o código-fonte e instala o pacote do projeto
COPY src/ ./src/
RUN uv sync --frozen --no-dev

# Usuário não-root + diretórios de cache com permissão correta
RUN useradd --create-home appuser \
    && mkdir -p /home/appuser/.cache/huggingface /home/appuser/.cache/uv \
    && chown -R appuser:appuser /home/appuser/.cache
USER appuser

ENV PATH="/app/.venv/bin:$PATH"

CMD ["python", "-m", "ia_local.main"]
