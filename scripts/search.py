"""Search papers: ``uv run python -m scripts.search 'your question'``."""

import argparse

from app.config import Settings
from app.embeddings import LocalEmbedder
from app.retrieval import search
from app.vector_store import QdrantVectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Search indexed research-paper chunks.")
    parser.add_argument("query")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    settings = Settings()
    results = search(
        args.query,
        embedder=LocalEmbedder(settings.embedding_model),
        store=QdrantVectorStore(url=settings.qdrant_url, collection_name=settings.collection_name),
        limit=args.limit,
    )
    for rank, result in enumerate(results, start=1):
        print(f"\n[{rank}] {result.document_name}, page {result.page_number}, score={result.score:.3f}")
        print(result.text)


if __name__ == "__main__":
    main()
