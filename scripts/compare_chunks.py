"""Compare chunk configurations on the EEG retrieval benchmark.

This experiment uses an in-memory Qdrant collection and never changes the
production index. Run with ``HF_HUB_OFFLINE=1 python -m scripts.compare_chunks``.
"""

import json
import unicodedata
from pathlib import Path

from qdrant_client import QdrantClient

from app.config import Settings
from app.embeddings import LocalEmbedder
from app.ingestion import index_pdf
from app.retrieval import search
from app.vector_store import QdrantVectorStore


def load_cases(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def evaluate(config: tuple[int, int], *, settings: Settings, cases: list[dict[str, object]]) -> int:
    chunk_size, chunk_overlap = config
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client=client, collection_name=f"chunks_{chunk_size}_{chunk_overlap}")
    embedder = LocalEmbedder(settings.embedding_model)
    pdfs = sorted(Path("data/papers").glob("*.pdf"))
    total_chunks = 0
    for pdf in pdfs:
        _, chunks = index_pdf(
            pdf,
            embedder=embedder,
            store=store,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            show_progress_bar=False,
        )
        total_chunks += chunks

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
        f"chunk_size={chunk_size} overlap={chunk_overlap} "
        f"chunks={total_chunks} recall={passed}/{len(cases)} ({passed / len(cases):.1%})"
    )
    return passed


def main() -> None:
    settings = Settings()
    cases = load_cases(Path("data/eval/qa_set.jsonl"))
    for config in ((500, 100), (800, 150), (1200, 200)):
        evaluate(config, settings=settings, cases=cases)


if __name__ == "__main__":
    main()
