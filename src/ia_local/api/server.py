"""API FastAPI OpenAI-compatible expondo Microsoft Agent Framework + RAG Qdrant."""

import hmac
import json
import time
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator
from functools import lru_cache
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ia_local import __version__
from ia_local.agents import (
    QdrantContextProvider,
    ask_clear_answer,
    ask_structured,
    create_agentic_rag_agent,
    create_technical_agent,
)
from ia_local.config import Settings, get_settings
from ia_local.core.observability import get_tracer, setup_observability
from ia_local.rag import QdrantRAGRetriever, RetrievedChunk, SearchMode

RAG_MODEL_ID = "ia-local-rag-ons"
AGENTIC_MODEL_ID = "ia-local-agentic-ons"

setup_observability()

_is_prod = get_settings().app_env.lower() == "production"

app = FastAPI(
    title="IA Local API (Microsoft Agent Framework + RAG)",
    version=__version__,
    description=(
        "Gateway HTTP OpenAI-compatible para conectar Open WebUI, Streamlit e fluxos "
        "automatizados (n8n, Power Automate, scripts) ao mesmo backend de RAG."
    ),
    docs_url=None if _is_prod else "/docs",
    redoc_url=None if _is_prod else "/redoc",
    openapi_url=None if _is_prod else "/openapi.json",
)


def verify_api_key(authorization: str | None = Header(default=None)) -> None:
    """Valida Bearer Token quando API_AUTH_KEY está configurado (fail-closed em produção)."""
    cfg = get_settings()
    expected = cfg.api_auth_key.strip()

    if not expected:
        if cfg.app_env.lower() == "production":
            raise HTTPException(
                status_code=503,
                detail="API_AUTH_KEY obrigatória em modo production.",
            )
        return

    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Credencial Bearer ausente ou inválida.")

    provided = authorization.removeprefix("Bearer ").strip()
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="API Key inválida.")


class ChatMessage(BaseModel):
    """Mensagem no formato padrão OpenAI Chat Completions."""

    role: str
    content: Any


class ChatCompletionRequest(BaseModel):
    """Payload padrão recebido por Open WebUI, SDKs OpenAI e automações."""

    model: str = RAG_MODEL_ID
    messages: list[ChatMessage]
    stream: bool = False
    temperature: float | None = None


class AskRequest(BaseModel):
    """Payload dedicado para fluxos automatizados (n8n, scripts, integrações corporativas)."""

    question: str = Field(min_length=1)
    use_rag: bool = True
    mode: SearchMode = "hibrida"
    submodulo: str | None = None
    versao: str | None = None
    top_k: int = Field(default=6, ge=1, le=10)
    structured: bool = False


@lru_cache
def get_retriever() -> QdrantRAGRetriever:
    """Mantém instância única do recuperador Qdrant/LlamaIndex no processo da API."""
    return QdrantRAGRetriever(get_settings())


def _extract_text_content(content: Any) -> str:
    """Extrai texto plano de mensagens string ou multimodais (lista de blocos)."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            str(block.get("text", ""))
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "\n".join(p for p in parts if p).strip()
    return str(content or "").strip()


def _extract_last_user_message(messages: list[ChatMessage]) -> str:
    """Retorna o texto da última mensagem enviada pelo usuário."""
    for msg in reversed(messages):
        if msg.role == "user":
            text = _extract_text_content(msg.content)
            if text:
                return text
    return ""


def _is_webui_auxiliary_task(prompt: str) -> bool:
    """Detecta prompts internos do Open WebUI (ex.: geração de título/tags da conversa)."""
    return prompt.lstrip().startswith("### Task:")


def _format_sources_footer(chunks: list[RetrievedChunk]) -> str:
    """Formata rodapé discreto com Submódulo, Versão e Páginas consultadas."""
    if not chunks:
        return ""
    grouped: dict[tuple[str, str], set[int]] = defaultdict(set)
    for chunk in chunks:
        grouped[(chunk.submodulo, chunk.versao)].add(chunk.pagina)

    lines = ["\n\n---\n**Fontes consultadas:**"]
    for (submodulo, versao), pages in sorted(grouped.items()):
        valid_pages = sorted(p for p in pages if p > 0)
        pages_str = ", ".join(str(p) for p in valid_pages) if valid_pages else "N/A"
        lines.append(f"- **Submódulo {submodulo}** (versão `{versao}`) — pág. {pages_str}")
    return "\n".join(lines)


async def run_rag_query(
    question: str,
    *,
    settings: Settings | None = None,
    use_rag: bool = True,
    mode: SearchMode = "hibrida",
    submodulo: str | None = None,
    versao: str | None = None,
    top_k: int = 6,
    structured: bool = False,
) -> tuple[Any, list[RetrievedChunk]]:
    """Executa consulta no agente Microsoft Agent Framework com ou sem QdrantContextProvider."""
    cfg = settings or get_settings()
    provider: QdrantContextProvider | None = None
    context_providers = None

    if use_rag:
        retriever = get_retriever()
        provider = QdrantContextProvider(
            retriever,
            top_k=top_k,
            submodulo=submodulo,
            versao=versao,
            mode=mode,
            structured_json=structured,
        )
        context_providers = [provider]

    agent = create_technical_agent(cfg, context_providers=context_providers)
    tracer = get_tracer("ia_local.api")
    with tracer.start_as_current_span("api.run_rag_query") as span:
        span.set_attribute("input.value", question)
        span.set_attribute("rag.enabled", use_rag)
        span.set_attribute("rag.mode", mode)
        span.set_attribute("llm.model", cfg.llm_model)
        if structured:
            result = await ask_structured(question, agent=agent, settings=cfg)
            span.set_attribute("output.value", result.resumo[:500])
            return result, (provider.last_chunks if provider else [])

        answer = await ask_clear_answer(question, agent=agent, settings=cfg)
        span.set_attribute("output.value", answer[:500])
        return answer, (provider.last_chunks if provider else [])


@app.get("/health")
def health() -> dict[str, Any]:
    """Healthcheck da API (enxuto em produção para não expor metadados internos)."""
    cfg = get_settings()
    if cfg.app_env.lower() == "production":
        return {"status": "ok"}
    return {
        "status": "ok",
        "version": __version__,
        "model": RAG_MODEL_ID,
        "llm_model": cfg.llm_model,
        "embed_model": cfg.embed_model,
        "collection": cfg.qdrant_collection,
    }


@app.get("/v1/models", dependencies=[Depends(verify_api_key)])
def list_models() -> dict[str, Any]:
    """Lista os agentes expostos no formato padrão OpenAI (lido pelo Open WebUI)."""
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {
                "id": RAG_MODEL_ID,
                "object": "model",
                "created": now,
                "owned_by": "ia-local-maf-rag",
            },
            {
                "id": AGENTIC_MODEL_ID,
                "object": "model",
                "created": now,
                "owned_by": "ia-local-maf-agentic",
            },
        ],
    }


async def run_agentic_query(question: str, *, settings: Settings | None = None) -> str:
    """Executa consulta no agente MAF com Tools autônomas de busca no Qdrant."""
    cfg = settings or get_settings()
    retriever = get_retriever()
    agent = create_agentic_rag_agent(retriever, settings=cfg)
    tracer = get_tracer("ia_local.api")
    with tracer.start_as_current_span("api.run_agentic_query") as span:
        span.set_attribute("input.value", question)
        span.set_attribute("llm.model", cfg.llm_model)
        answer = await ask_clear_answer(question, agent=agent, settings=cfg)
        span.set_attribute("output.value", answer[:500])
        return answer


@app.post("/v1/chat/completions", dependencies=[Depends(verify_api_key)])
async def chat_completions(request: ChatCompletionRequest) -> Any:
    """Endpoint OpenAI-compatible para Open WebUI, SDKs e automações."""
    question = _extract_last_user_message(request.messages)
    if not question:
        raise HTTPException(status_code=400, detail="Nenhuma mensagem de usuário encontrada.")

    max_chars = get_settings().max_question_chars
    if len(question) > max_chars:
        raise HTTPException(
            status_code=413,
            detail=f"Mensagem excede o limite de {max_chars} caracteres.",
        )

    is_aux = _is_webui_auxiliary_task(question)
    model_name = request.model or RAG_MODEL_ID

    if not is_aux and model_name == AGENTIC_MODEL_ID:
        full_content = await run_agentic_query(question)
    else:
        answer_text, chunks = await run_rag_query(
            question,
            use_rag=not is_aux,
            structured=False,
        )
        full_content = str(answer_text)
        if not is_aux:
            full_content += _format_sources_footer(chunks)

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    if request.stream:

        async def _sse_stream() -> AsyncIterator[str]:
            first_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": full_content},
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n"

            done_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(done_chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_sse_stream(), media_type="text/event-stream")

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": full_content},
                "finish_reason": "stop",
            }
        ],
    }


@app.post("/ask", dependencies=[Depends(verify_api_key)])
async def ask_endpoint(request: AskRequest) -> dict[str, Any]:
    """Endpoint direto para fluxos automatizados (texto claro ou JSON estruturado)."""
    max_chars = get_settings().max_question_chars
    if len(request.question) > max_chars:
        raise HTTPException(
            status_code=413,
            detail=f"Pergunta excede o limite de {max_chars} caracteres.",
        )
    t0 = time.perf_counter()
    result, chunks = await run_rag_query(
        request.question,
        use_rag=request.use_rag,
        mode=request.mode,
        submodulo=request.submodulo,
        versao=request.versao,
        top_k=request.top_k,
        structured=request.structured,
    )
    elapsed = round(time.perf_counter() - t0, 2)

    sources = [
        {
            "documento": c.documento,
            "submodulo": c.submodulo,
            "versao": c.versao,
            "secao": c.secao,
            "pagina": c.pagina,
            "score": c.score,
        }
        for c in chunks
    ]

    if request.structured:
        return {
            "structured_response": result.model_dump(),
            "sources": sources,
            "elapsed_seconds": elapsed,
        }

    return {
        "answer": str(result),
        "sources": sources,
        "elapsed_seconds": elapsed,
    }
