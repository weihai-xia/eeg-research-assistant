"""Batch-index every PDF in ``data/papers`` with one shared embedder."""

import argparse
from pathlib import Path

import pymupdf

from app.config import Settings
from app.embeddings import LocalEmbedder
from app.ingestion import index_pdf
from app.vector_store import QdrantVectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Index all EEG PDFs in one batch.")
    parser.add_argument("--papers-dir", type=Path, default=Path("data/papers"))
    parser.add_argument("--quiet", action="store_true", help="Disable embedding progress bars")
    parser.add_argument("--offset", type=int, default=0, help="Start index in sorted PDF list")
    parser.add_argument("--limit", type=int, default=None, help="Maximum PDFs to process")
    args = parser.parse_args()

    settings = Settings()
    all_pdfs = sorted(args.papers_dir.glob("*.pdf"))
    pdfs = all_pdfs[args.offset : args.offset + args.limit if args.limit is not None else None]
    if not pdfs:
        raise SystemExit(f"No PDF files found in {args.papers_dir}")

    embedder = LocalEmbedder(settings.embedding_model)
    store = QdrantVectorStore(url=settings.qdrant_url, collection_name=settings.collection_name)
    total_pages = 0
    total_chunks = 0
    failed: list[tuple[str, str]] = []
    for index, pdf in enumerate(pdfs, start=1):
        try:
            pages, chunks = index_pdf(
                pdf,
                embedder=embedder,
                store=store,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                show_progress_bar=not args.quiet,
            )
        except (OSError, RuntimeError, ValueError, pymupdf.FileDataError) as error:
            failed.append((pdf.name, str(error)))
            print(f"[{index}/{len(pdfs)}] FAILED {pdf.name}: {error}")
            continue
        total_pages += pages
        total_chunks += chunks
        print(f"[{index}/{len(pdfs)}] {pdf.name}: {pages} pages, {chunks} chunks")

    print(
        f"Indexed {len(pdfs) - len(failed)}/{len(pdfs)} PDFs, "
        f"{total_pages} text pages, {total_chunks} chunks."
    )
    if failed:
        print("Failed files:")
        for filename, error in failed:
            print(f"- {filename}: {error}")


if __name__ == "__main__":
    main()
