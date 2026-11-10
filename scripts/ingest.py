"""Index one PDF: ``uv run python -m scripts.ingest path/to/paper.pdf``."""

import argparse
from pathlib import Path

from app.config import Settings
from app.embeddings import LocalEmbedder
from app.ingestion import index_pdf
from app.vector_store import QdrantVectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Index a research PDF into Qdrant.")
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args()

    settings = Settings()
    embedder = LocalEmbedder(settings.embedding_model)
    store = QdrantVectorStore(url=settings.qdrant_url, collection_name=settings.collection_name)
    try:
        page_count, chunk_count = index_pdf(
            args.pdf,
            embedder=embedder,
            store=store,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(f"Indexed {chunk_count} chunks from {args.pdf.name} across {page_count} text pages.")


if __name__ == "__main__":
    main()
