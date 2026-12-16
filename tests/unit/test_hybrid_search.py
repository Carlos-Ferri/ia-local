"""Testes unitários da busca lexical BM25, filtros de metadados e fusão RRF."""

from ia_local.rag import (
    RetrievedChunk,
    lexical_search_bm25,
    reciprocal_rank_fusion,
    tokenize_pt,
)


def _sample_corpus() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            texto="Conforme item 7.8 deste submódulo, o relatório pré-operacional é revisado.",
            documento="Submódulo 21.2 2016.12.pdf",
            submodulo="21.2",
            versao="2016.12",
            secao="5 RESPONSABILIDADES",
            pagina=6,
            score=0.0,
        ),
        RetrievedChunk(
            texto="Os ensaios de comissionamento validam o desempenho da instalação no SIN.",
            documento="Submódulo 21.3_Rev_1.0.pdf",
            submodulo="21.3",
            versao="Rev_1.0",
            secao="3 OBJETIVO",
            pagina=3,
            score=0.0,
        ),
        RetrievedChunk(
            texto="A programação de intervenções na Rede de Operação segue prazos do ONS.",
            documento="Submódulo 6.5 2020.03.pdf",
            submodulo="6.5",
            versao="2020.03",
            secao="4 CRITÉRIOS",
            pagina=10,
            score=0.0,
        ),
    ]


def test_tokenize_pt_preserves_technical_codes_and_strips_accents() -> None:
    """Garante preservação de códigos como 21.2 e 7.8 e remoção de acentos."""
    tokens = tokenize_pt("Pré-operação: item 7.8 do Submódulo 21.2!")
    assert "7.8" in tokens
    assert "21.2" in tokens
    assert "submodulo" in tokens


def test_lexical_search_bm25_finds_exact_item_code() -> None:
    """Busca lexical encontra diretamente referências exatas como 'item 7.8'."""
    hits = lexical_search_bm25("prazo definido no item 7.8", _sample_corpus(), top_k=2)
    assert len(hits) >= 1
    assert hits[0].submodulo == "21.2"
    assert hits[0].pagina == 6


def test_lexical_search_bm25_respects_metadata_filters() -> None:
    """Filtros de submódulo/versão restringem corretamente os candidatos do BM25."""
    hits = lexical_search_bm25(
        "instalação no SIN",
        _sample_corpus(),
        top_k=5,
        submodulo="21.3",
        versao="Rev_1.0",
    )
    assert len(hits) == 1
    assert hits[0].submodulo == "21.3"
    assert hits[0].versao == "Rev_1.0"


def test_reciprocal_rank_fusion_promotes_consensus_chunk() -> None:
    """Trecho bem ranqueado em vetorial e lexical simultaneamente fica em 1º lugar no RRF."""
    corpus = _sample_corpus()
    c_21_2, c_21_3, c_6_5 = corpus

    vector_hits = [c_21_3, c_21_2]
    lexical_hits = [c_21_2, c_6_5]

    fused = reciprocal_rank_fusion(vector_hits, lexical_hits, top_k=3)
    assert fused[0].submodulo == "21.2"
    assert len(fused) == 3
