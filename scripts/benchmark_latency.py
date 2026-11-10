"""Benchmark retrieval and optional Ollama generation latency."""

import argparse
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

from app.config import Settings
from app.embeddings import LocalEmbedder
from app.ollama_provider import OllamaProvider
from app.rag import format_evidence
from app.retrieval import search_with_timings
from app.vector_store import QdrantVectorStore


def load_questions(path: Path, limit: int) -> list[str]:
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [str(case["question"]) for case in cases[:limit]]


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * fraction))
    return ordered[index]


def summary(values: list[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.fmean(values) if values else 0.0,
        "p50_ms": percentile(values, 0.50),
        "p95_ms": percentile(values, 0.95),
        "min_ms": min(values) if values else 0.0,
        "max_ms": max(values) if values else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark EEG RAG latency by corpus size.")
    parser.add_argument("--dataset", type=Path, default=Path("data/eval/qa_set.jsonl"))
    parser.add_argument("--questions", type=int, default=8)
    parser.add_argument(
        "--corpus-sizes",
        type=int,
        nargs="+",
        default=[10, 25, 50, 0],
        help="Number of indexed papers; 0 means the full collection",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--with-ollama", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("data/eval/latency_results.jsonl"))
    args = parser.parse_args()

    settings = Settings()
    embedder = LocalEmbedder(settings.embedding_model)
    store = QdrantVectorStore(url=settings.qdrant_url, collection_name=settings.collection_name)
    provider = OllamaProvider(
        base_url=settings.ollama_url,
        model=settings.ollama_model,
        timeout_seconds=settings.ollama_timeout_seconds,
    )
    questions = load_questions(args.dataset, args.questions)
    all_documents = [str(item["document"]) for item in store.list_documents()]
    output_records: list[dict[str, object]] = []
    retrieval_limit = args.limit or settings.retrieval_limit

    for requested_size in sorted(set(args.corpus_sizes)):
        selected_documents = None if requested_size == 0 else all_documents[:requested_size]
        rows: list[dict[str, float]] = []
        for question in questions:
            results, timings = search_with_timings(
                question,
                embedder=embedder,
                store=store,
                limit=retrieval_limit,
                document_names=selected_documents,
                lexical_weight=settings.lexical_weight,
            )
            generation_ms = 0.0
            if args.with_ollama and results:
                generation_start = time.perf_counter()
                provider.answer(question=question, context=format_evidence(results))
                generation_ms = (time.perf_counter() - generation_start) * 1000
            rows.append(
                {
                    "embedding_ms": timings.embedding_ms,
                    "vector_ms": timings.vector_ms,
                    "bm25_ms": timings.bm25_ms,
                    "rerank_ms": timings.rerank_ms,
                    "retrieval_ms": timings.total_ms,
                    "generation_ms": generation_ms,
                    "total_ms": timings.total_ms + generation_ms,
                }
            )
        metrics = {
            key: summary([row[key] for row in rows])
            for key in (
                "embedding_ms",
                "vector_ms",
                "bm25_ms",
                "rerank_ms",
                "retrieval_ms",
                "generation_ms",
                "total_ms",
            )
        }
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "task": "latency",
            "dataset": str(args.dataset),
            "config": {
                "embedding_model": settings.embedding_model,
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
                "retrieval_limit": retrieval_limit,
                "lexical_weight": settings.lexical_weight,
                "ollama_model": settings.ollama_model if args.with_ollama else None,
            },
            "corpus": {
                "requested_papers": requested_size,
                "indexed_papers": len(selected_documents) if selected_documents is not None else len(all_documents),
                "queries": len(questions),
            },
            "metrics": metrics,
            "samples": rows,
        }
        output_records.append(record)
        print(
            f"papers={record['corpus']['indexed_papers']} queries={len(questions)} "
            f"retrieval_mean_ms={metrics['retrieval_ms']['mean_ms']:.1f} "
            f"total_mean_ms={metrics['total_ms']['mean_ms']:.1f}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as file:
        for record in output_records:
            json.dump(record, file, ensure_ascii=False)
            file.write("\n")
    print(f"Latency records appended to {args.output}")


if __name__ == "__main__":
    main()
