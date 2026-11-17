"""Benchmark online RAG latency by query route and Ollama warm-up state."""

import argparse
import json
import statistics
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from app.config import Settings
from app.embeddings import LocalEmbedder
from app.ollama_provider import OllamaProvider
from app.rag import RAGService
from app.vector_store import QdrantVectorStore

SCENARIOS = {
    "single_paper": "conformer_motivation",
    "two_paper_comparison": "compare_hyperbolic_methods",
    "three_paper_summary": "multihop_eeg_generalization_toolkit",
}


class TimedProvider:
    """Record Ollama time by operation while preserving the provider interface."""

    def __init__(self, provider: OllamaProvider) -> None:
        self.provider = provider
        self.stage_ms: dict[str, float] = defaultdict(float)

    def reset(self) -> None:
        self.stage_ms.clear()

    def _measure(self, stage: str, callback: Callable[[], str]) -> str:
        started = time.perf_counter()
        result = callback()
        self.stage_ms[stage] += (time.perf_counter() - started) * 1000
        return result

    def answer(self, *, question: str, context: str) -> str:
        return self._measure(
            "answer",
            lambda: self.provider.answer(question=question, context=context),
        )

    def answer_source(self, *, question: str, document: str, context: str) -> str:
        return self._measure(
            "source_extraction",
            lambda: self.provider.answer_source(
                question=question,
                document=document,
                context=context,
            ),
        )

    def synthesize_multi_hop(self, *, question: str, source_notes: str) -> str:
        return self._measure(
            "synthesis",
            lambda: self.provider.synthesize_multi_hop(
                question=question,
                source_notes=source_notes,
            ),
        )

    def repair_answer(
        self,
        *,
        question: str,
        context: str,
        draft: str,
        failures: list[str],
    ) -> str:
        return self._measure(
            "repair",
            lambda: self.provider.repair_answer(
                question=question,
                context=context,
                draft=draft,
                failures=failures,
            ),
        )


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


def load_cases(path: Path) -> dict[str, dict[str, object]]:
    return {
        str(case["id"]): case
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for case in [json.loads(line)]
    }


def measure_case(
    service: RAGService,
    provider: TimedProvider,
    question: str,
    *,
    limit: int,
    iteration: int,
) -> dict[str, object]:
    provider.reset()
    started = time.perf_counter()
    answer = service.ask(question, limit=limit)
    total_ms = (time.perf_counter() - started) * 1000
    stage = dict(provider.stage_ms)
    generation_ms = sum(stage.values())
    return {
        "iteration": iteration,
        "phase": "first_generation" if iteration == 0 else "warm_generation",
        "route": service.last_route.mode,
        "retrieval_ms": service.last_timings.get("retrieval_ms", 0.0),
        "source_extraction_ms": stage.get("source_extraction", 0.0),
        "synthesis_ms": stage.get("synthesis", 0.0),
        "answer_ms": stage.get("answer", 0.0),
        "repair_ms": stage.get("repair", 0.0),
        "generation_ms": generation_ms,
        "total_ms": total_ms,
        "insufficient_evidence": answer.insufficient_evidence,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark online RAG latency by route.")
    parser.add_argument("--dataset", type=Path, default=Path("data/eval/qa_set.jsonl"))
    parser.add_argument("--runs", type=int, default=2, help="One first request plus warm requests")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=sorted(SCENARIOS),
        default=sorted(SCENARIOS),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/eval/latency_results.jsonl"),
    )
    args = parser.parse_args()
    if args.runs < 1:
        raise SystemExit("--runs must be positive")

    settings = Settings()
    cases = load_cases(args.dataset)
    embedder = LocalEmbedder(settings.embedding_model)
    store = QdrantVectorStore(url=settings.qdrant_url, collection_name=settings.collection_name)
    retrieval_limit = args.limit or settings.retrieval_limit
    output_records: list[dict[str, object]] = []

    for scenario in args.scenarios:
        case_id = SCENARIOS[scenario]
        case = cases.get(case_id)
        if case is None:
            raise SystemExit(f"Scenario case is missing from dataset: {case_id}")
        provider = TimedProvider(
            OllamaProvider(
                base_url=settings.ollama_url,
                model=settings.ollama_model,
                timeout_seconds=settings.ollama_timeout_seconds,
            )
        )
        service = RAGService(
            embedder=embedder,
            store=store,
            provider=provider,
            min_retrieval_score=settings.min_retrieval_score,
            lexical_weight=settings.lexical_weight,
        )
        samples = [
            measure_case(
                service,
                provider,
                str(case["question"]),
                limit=retrieval_limit,
                iteration=iteration,
            )
            for iteration in range(args.runs)
        ]
        metric_keys = (
            "retrieval_ms",
            "source_extraction_ms",
            "synthesis_ms",
            "answer_ms",
            "repair_ms",
            "generation_ms",
            "total_ms",
        )
        metrics = {
            key: summary([float(sample[key]) for sample in samples])
            for key in metric_keys
        }
        first = [sample for sample in samples if sample["phase"] == "first_generation"]
        warm = [sample for sample in samples if sample["phase"] == "warm_generation"]
        phase_metrics = {
            "first_generation": summary([float(sample["generation_ms"]) for sample in first]),
            "warm_generation": summary([float(sample["generation_ms"]) for sample in warm]),
        }
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "task": "latency_scenarios",
            "dataset": str(args.dataset),
            "scenario": scenario,
            "case_id": case_id,
            "config": {
                "embedding_model": settings.embedding_model,
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
                "retrieval_limit": retrieval_limit,
                "lexical_weight": settings.lexical_weight,
                "ollama_model": settings.ollama_model,
                "runs": args.runs,
                "warmup_definition": "first request versus subsequent requests with the model kept alive",
            },
            "metrics": metrics,
            "phase_metrics": phase_metrics,
            "samples": samples,
        }
        output_records.append(record)
        print(
            f"scenario={scenario} runs={args.runs} "
            f"retrieval_mean_ms={metrics['retrieval_ms']['mean_ms']:.1f} "
            f"generation_mean_ms={metrics['generation_ms']['mean_ms']:.1f} "
            f"total_mean_ms={metrics['total_ms']['mean_ms']:.1f}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as file:
        for record in output_records:
            json.dump(record, file, ensure_ascii=False)
            file.write("\n")
    print(f"Latency scenario records appended to {args.output}")


if __name__ == "__main__":
    main()
