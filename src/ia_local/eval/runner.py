"""Executor de avaliação automatizada do RAG (Fase 5 — v5) com tracing OpenTelemetry."""

import argparse
import asyncio
import json
import time
from pathlib import Path

from ia_local.agents import QdrantContextProvider, ask_clear_answer, create_technical_agent
from ia_local.config import Settings, get_settings
from ia_local.core.observability import flush_observability, get_tracer, setup_observability
from ia_local.eval.metrics import (
    EvalCase,
    EvalResult,
    compute_hit_rate,
    compute_keyword_coverage,
    compute_reciprocal_rank,
)
from ia_local.rag import QdrantRAGRetriever, SearchMode

DEFAULT_DATASET = Path("tests/eval/dataset_ons.json")
DEFAULT_REPORT = Path("data/eval_report.json")


def load_eval_dataset(path: Path = DEFAULT_DATASET) -> list[EvalCase]:
    """Carrega e valida os casos de avaliação em JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in raw]


async def evaluate_dataset(
    cases: list[EvalCase],
    *,
    settings: Settings | None = None,
    mode: SearchMode = "hibrida",
    top_k: int = 5,
) -> dict[str, object]:
    """Executa todos os casos contra Qdrant + Ollama e consolida métricas agregadas."""
    cfg = settings or get_settings()
    setup_observability(cfg)
    retriever = QdrantRAGRetriever(cfg)
    tracer = get_tracer("ia_local.eval")

    results: list[EvalResult] = []
    for case in cases:
        provider = QdrantContextProvider(
            retriever,
            top_k=top_k,
            mode=mode,
            structured_json=False,
        )
        agent = create_technical_agent(cfg, context_providers=[provider])

        with tracer.start_as_current_span("eval.case") as span:
            span.set_attribute("eval.case_id", case.id)
            span.set_attribute("eval.expected_submodulo", case.submodulo_esperado)
            span.set_attribute("input.value", case.pergunta)

            t0 = time.perf_counter()
            answer = await ask_clear_answer(case.pergunta, agent=agent, settings=cfg)
            elapsed = round(time.perf_counter() - t0, 2)

            retrieved_subs = [c.submodulo for c in provider.last_chunks]
            hit = compute_hit_rate(retrieved_subs, case.submodulo_esperado)
            rr = compute_reciprocal_rank(retrieved_subs, case.submodulo_esperado)
            kw_cov = compute_keyword_coverage(answer, case.palavras_chave_esperadas)
            has_citation = (
                case.submodulo_esperado in answer or case.submodulo_esperado in retrieved_subs
            )

            span.set_attribute("eval.hit", hit)
            span.set_attribute("eval.mrr", rr)
            span.set_attribute("eval.keyword_coverage", kw_cov)
            span.set_attribute("eval.latency_seconds", elapsed)
            span.set_attribute("output.value", answer[:400])

        results.append(
            EvalResult(
                id=case.id,
                submodulo_esperado=case.submodulo_esperado,
                submodulos_recuperados=retrieved_subs,
                hit=hit,
                reciprocal_rank=rr,
                keyword_coverage=kw_cov,
                has_citation=has_citation,
                latency_seconds=elapsed,
                resposta_preview=answer[:200].replace("\n", " "),
            )
        )

    flush_observability()

    total = len(results)
    summary = {
        "total_casos": total,
        "modo_busca": mode,
        "top_k": top_k,
        "hit_rate": round(sum(r.hit for r in results) / total, 4) if total else 0.0,
        "mrr": round(sum(r.reciprocal_rank for r in results) / total, 4) if total else 0.0,
        "cobertura_termos_media": round(sum(r.keyword_coverage for r in results) / total, 4)
        if total
        else 0.0,
        "latencia_media_s": round(sum(r.latency_seconds for r in results) / total, 2)
        if total
        else 0.0,
        "resultados": [r.model_dump() for r in results],
    }
    return summary


def main() -> None:
    """CLI para executar a bateria de avaliação RAG v5."""
    parser = argparse.ArgumentParser(description="Executa avaliação sistemática do RAG (v5).")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--mode", choices=["hibrida", "vetorial", "lexical"], default="hibrida")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    cases = load_eval_dataset(args.dataset)
    report = asyncio.run(evaluate_dataset(cases, mode=args.mode, top_k=args.top_k))

    print("\n=== RELATÓRIO DE AVALIAÇÃO RAG (v5) ===")
    print(f"Casos avaliados        : {report['total_casos']} (modo={report['modo_busca']})")
    print(f"Hit Rate@{args.top_k}             : {report['hit_rate'] * 100:.1f}%")
    print(f"MRR (Ranking médio)    : {report['mrr']:.3f}")
    print(f"Cobertura de termos    : {report['cobertura_termos_media'] * 100:.1f}%")
    print(f"Latência média         : {report['latencia_media_s']} s")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRelatório salvo em: {args.output}")


if __name__ == "__main__":
    main()
