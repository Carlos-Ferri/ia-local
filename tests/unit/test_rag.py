"""Testes unitários do módulo RAG (extração de metadados e QdrantContextProvider)."""

import asyncio
from types import SimpleNamespace

from ia_local.agents import QdrantContextProvider, format_chunks_for_prompt
from ia_local.rag import RetrievedChunk, parse_ons_filename


def test_parse_ons_filename_with_full_prefix() -> None:
    """Extrai módulo, submódulo e versão de nomes completos da subpasta do ONS."""
    meta = parse_ons_filename(
        "_ProcedimentosDeRede_Módulo 21_Submódulo 21.2_Submódulo 21.2 2016.12.pdf"
    )
    assert meta["modulo"] == "21"
    assert meta["submodulo"] == "21.2"
    assert meta["versao"] == "2016.12"


def test_parse_ons_filename_with_revision() -> None:
    """Extrai revisão no formato Rev_X.Y."""
    meta = parse_ons_filename(
        "_ProcedimentosDeRede_Módulo 21_Submódulo 21.3_Submódulo 21.3_Rev_1.0.pdf"
    )
    assert meta["modulo"] == "21"
    assert meta["submodulo"] == "21.3"
    assert meta["versao"] == "Rev_1.0"


def test_parse_ons_filename_short_name() -> None:
    """Extrai módulo inferido do submódulo quando o prefixo Módulo não está no nome."""
    meta = parse_ons_filename("Submódulo 6.5 2020.03.pdf")
    assert meta["modulo"] == "6"
    assert meta["submodulo"] == "6.5"
    assert meta["versao"] == "2020.03"


def test_qdrant_context_provider_injects_grounding_instructions() -> None:
    """Valida que o ContextProvider do MAF injeta trechos e citações antes da chamada ao LLM."""
    fake_chunks = [
        RetrievedChunk(
            texto="Os estudos pré-operacionais avaliam o impacto da integração no SIN.",
            documento="Submódulo 21.2 2016.12.pdf",
            submodulo="21.2",
            versao="2016.12",
            secao="2. OBJETIVO",
            pagina=4,
            score=0.89,
        )
    ]

    class FakeRetriever:
        def retrieve(self, query: str, **kwargs: object) -> list[RetrievedChunk]:
            assert "pré-operacionais" in query
            return fake_chunks

    extended: list[tuple[str, str]] = []
    fake_context = SimpleNamespace(
        input_messages=[SimpleNamespace(text="O que são estudos pré-operacionais?")],
        get_messages=lambda: [],
        extend_instructions=lambda source_id, instr: extended.append((source_id, instr)),
    )
    provider = QdrantContextProvider(FakeRetriever())
    state: dict[str, object] = {}

    asyncio.run(
        provider.before_run(agent=None, session=None, context=fake_context, state=state)  # type: ignore[arg-type]
    )

    assert state["last_chunks_count"] == 1
    assert len(extended) == 1
    source_id, instructions = extended[0]
    assert source_id == "qdrant_rag"
    assert "Submódulo: 21.2" in instructions
    assert "Página: 4" in instructions
    assert "2. OBJETIVO" in instructions


def test_format_chunks_for_prompt_empty() -> None:
    """Garante instrução explícita quando nenhum trecho relevante é encontrado."""
    prompt = format_chunks_for_prompt([])
    assert "requer_documentacao=true" in prompt
