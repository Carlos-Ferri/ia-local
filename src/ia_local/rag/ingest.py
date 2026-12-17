"""Pipeline de ingestão de documentos: Docling -> LlamaIndex -> Ollama (bge-m3) -> Qdrant."""

import argparse
from pathlib import Path
from typing import Any

from docling.chunking import HybridChunker
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from ia_local.config import Settings, get_settings
from ia_local.rag.metadata import parse_ons_filename


def _extract_page_and_section(chunk: Any) -> tuple[int, str]:
    """Extrai número da página e seção (heading) dos metadados de um chunk do Docling."""
    meta = getattr(chunk, "meta", None)
    headings = getattr(meta, "headings", None) or []
    secao = " > ".join(str(h) for h in headings) if headings else "Geral"

    pagina = 0
    doc_items = getattr(meta, "doc_items", None) or []
    for item in doc_items:
        prov_list = getattr(item, "prov", None) or []
        if prov_list:
            page_no = getattr(prov_list[0], "page_no", None)
            if page_no is not None:
                pagina = int(page_no)
                break

    return pagina, secao


def build_nodes_from_pdf(
    pdf_path: Path,
    *,
    converter: DocumentConverter,
    chunker: HybridChunker,
    base_dir: Path,
) -> list[TextNode]:
    """Converte um PDF via Docling e gera TextNodes do LlamaIndex com metadados completos."""
    result = converter.convert(str(pdf_path))
    doc = result.document
    file_meta = parse_ons_filename(pdf_path.name)
    rel_path = str(pdf_path.relative_to(base_dir))

    nodes: list[TextNode] = []
    for idx, chunk in enumerate(chunker.chunk(dl_doc=doc)):
        text = chunker.contextualize(chunk=chunk).strip()
        if not text:
            continue
        pagina, secao = _extract_page_and_section(chunk)
        metadata = {
            **file_meta,
            "secao": secao,
            "pagina": pagina,
            "chunk_index": idx,
            "caminho_relativo": rel_path,
        }
        nodes.append(TextNode(text=text, metadata=metadata))

    return nodes


def ingest_directory(
    docs_dir: Path | None = None,
    *,
    settings: Settings | None = None,
    recreate_collection: bool = False,
) -> dict[str, int]:
    """Ingere recursivamente todos os PDFs de um diretório para o Qdrant."""
    cfg = settings or get_settings()
    target_dir = docs_dir or Path(cfg.docs_dir)

    pdf_files = sorted(target_dir.rglob("*.pdf"))
    if not pdf_files:
        msg = f"Nenhum arquivo PDF encontrado em {target_dir}"
        raise FileNotFoundError(msg)

    # PDFs digitais do ONS já possuem camada de texto nativa; desativar OCR acelera muito o parsing
    pdf_options = PdfPipelineOptions(do_ocr=False)
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options)}
    )
    chunker = HybridChunker(max_tokens=512)

    all_nodes: list[TextNode] = []
    for pdf_path in pdf_files:
        print(f"Processando com Docling: {pdf_path.name} ...")
        nodes = build_nodes_from_pdf(
            pdf_path,
            converter=converter,
            chunker=chunker,
            base_dir=target_dir,
        )
        print(f"  -> {len(nodes)} chunks gerados")
        all_nodes.extend(nodes)

    client = QdrantClient(
        url=cfg.qdrant_url,
        api_key=cfg.qdrant_api_key,
        check_compatibility=False,
    )
    if recreate_collection and client.collection_exists(cfg.qdrant_collection):
        print(f"Recriando coleção '{cfg.qdrant_collection}' no Qdrant...")
        client.delete_collection(cfg.qdrant_collection)

    embed_model = OllamaEmbedding(
        model_name=cfg.embed_model,
        base_url=cfg.ollama_base_url,
    )
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=cfg.qdrant_collection,
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    print(
        f"Indexando {len(all_nodes)} chunks no Qdrant ({cfg.qdrant_collection}) "
        f"usando {cfg.embed_model}..."
    )
    VectorStoreIndex(
        nodes=all_nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=False,
    )

    return {"arquivos": len(pdf_files), "chunks": len(all_nodes)}


def main() -> None:
    """CLI de ingestão de documentos PDF para o Qdrant."""
    parser = argparse.ArgumentParser(description="Ingere PDFs com Docling + LlamaIndex no Qdrant.")
    parser.add_argument("--docs-dir", type=Path, default=None, help="Diretório com PDFs.")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Recria a coleção no Qdrant do zero antes de indexar.",
    )
    args = parser.parse_args()

    stats = ingest_directory(args.docs_dir, recreate_collection=args.recreate)
    print(f"Ingestão concluída: {stats['arquivos']} arquivos | {stats['chunks']} chunks indexados.")


if __name__ == "__main__":
    main()
