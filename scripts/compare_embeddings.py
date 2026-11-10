"""Compare embedding models on the fixed EEG retrieval benchmark.

The experiment uses an in-memory Qdrant collection and never changes production
data. Models must already be cached when using ``HF_HUB_OFFLINE=1``.
"""

import argparse
import json
import unicodedata
from pathlib import Path

from qdrant_client import QdrantClient

from app.config import Settings
from app.embeddings import LocalEmbedder
from app.ingestion import chunk_pages, extract_pdf_pages
from app.retrieval import search
from app.vector_store import QdrantVectorStore


def load_cases(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def evaluate_model(
    model_name: str,
    *,
    settings: Settings,
    cases: list[dict[str, object]],
) -> None:
    embedder = LocalEmbedder(model_name)
    store = QdrantVectorStore(
        client=QdrantClient(":memory:"),
        collection_name="embedding_comparison",
    )
    total_chunks = 0
    for pdf in sorted(Path("data/papers").glob("*.pdf")):
        pages = extract_pdf_pages(pdf)
        chunks = chunk_pages(
            pages,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        vectors = embedder.embed_documents([chunk.text for chunk in chunks], show_progress_bar=False)
        store.upsert(chunks, vectors)
        total_chunks += len(chunks)

    passed = 0
    for case in cases:
        results = search(
            str(case["question"]),
            embedder=embedder,
            store=store,
            limit=settings.retrieval_limit,
        )
        documents = {result.document_name for result in results}
        pages = {result.page_number for result in results}
        text = unicodedata.normalize(
            "NFKC", "\n".join(result.text for result in results)
        ).lower()
        document_ok = bool(documents & set(case["expected_documents"]))
        page_ok = bool(pages & set(case["expected_pages"]))
        keyword_ok = all(str(word).lower() in text for word in case.get("must_contain", []))
        passed += int(document_ok and page_ok and keyword_ok)

    print(
        f"model={model_name} chunks={total_chunks} "
        f"recall={passed}/{len(cases)} ({passed / len(cases):.1%})"
    )


def main() -> None:
    settings = Settings()
    parser = argparse.ArgumentParser(description="Compare EEG embedding models.")
    parser.add_argument(
        "--model",
        dest="models",
        action="append",
        help="Embedding model name (repeatable). Defaults to baseline plus candidates.",
    )
    args = parser.parse_args()
    models = args.models or [
        settings.embedding_model,
        "BAAI/bge-base-en-v1.5",
        "intfloat/e5-base-v2",
    ]
    cases = load_cases(Path("data/eval/qa_set.jsonl"))
    for model_name in models:
        try:
            evaluate_model(model_name, settings=settings, cases=cases)
        except OSError as error:
            print(f"model={model_name} unavailable: {error}")


if __name__ == "__main__":
    main()
