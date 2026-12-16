"""Módulo de avaliação sistemática do RAG (Versão 5)."""

from ia_local.eval.metrics import (
    EvalCase,
    EvalResult,
    compute_hit_rate,
    compute_keyword_coverage,
    compute_reciprocal_rank,
)

__all__ = [
    "EvalCase",
    "EvalResult",
    "compute_hit_rate",
    "compute_keyword_coverage",
    "compute_reciprocal_rank",
]
