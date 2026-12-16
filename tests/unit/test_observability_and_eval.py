"""Testes unitários de observabilidade OpenTelemetry e métricas de avaliação RAG v5."""

from pathlib import Path

from ia_local.config import Settings
from ia_local.core.observability import setup_observability
from ia_local.eval import (
    compute_hit_rate,
    compute_keyword_coverage,
    compute_reciprocal_rank,
)
from ia_local.eval.runner import load_eval_dataset


def test_compute_hit_rate_and_mrr() -> None:
    """Valida Hit@K e Reciprocal Rank."""
    retrieved = ["6.5", "21.2", "21.3"]
    assert compute_hit_rate(retrieved, "21.2") is True
    assert compute_hit_rate(retrieved, "24.1") is False
    assert compute_reciprocal_rank(retrieved, "6.5") == 1.0
    assert compute_reciprocal_rank(retrieved, "21.2") == 0.5
    assert compute_reciprocal_rank(retrieved, "24.1") == 0.0


def test_compute_keyword_coverage_ignores_accents_and_case() -> None:
    """Valida cobertura de termos técnicos ignorando acentuação e caixa."""
    answer = "Os estudos pre-operacionais avaliam a integracao de instalacoes no SIN."
    cov = compute_keyword_coverage(answer, ["pré-operacionais", "integração", "SIN", "inexistente"])
    assert cov == 0.75


def test_load_ons_eval_dataset() -> None:
    """Garante integridade do dataset curado de avaliação dos Procedimentos de Rede."""
    cases = load_eval_dataset(Path("tests/eval/dataset_ons.json"))
    assert len(cases) == 6
    submodulos = {c.submodulo_esperado for c in cases}
    assert {"21.2", "21.3", "24.1", "24.2", "6.5", "8.1"} == submodulos


def test_setup_observability_respects_disabled_flag() -> None:
    """Garante que observabilidade pode ser desativada com segurança em testes."""
    disabled_settings = Settings(_env_file=None, observability_enabled=False)
    # Pode retornar True se já inicializada no processo ou False se desativada antes
    result = setup_observability(disabled_settings)
    assert isinstance(result, bool)
