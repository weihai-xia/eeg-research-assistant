"""Evaluate grounded answer quality against the EEG benchmark questions."""

import argparse
import json
import re
import unicodedata
from datetime import UTC, datetime
from pathlib import Path

from app.config import Settings
from app.embeddings import LocalEmbedder
from app.ollama_provider import OllamaProvider
from app.rag import RAGService, validate_answer_citations
from app.vector_store import QdrantVectorStore


def load_cases(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def normalise(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def answer_sentences(text: str) -> list[str]:
    """Split an answer into short units for semantic point matching."""
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text) if part.strip()]
    return sentences or [text.strip()]


def semantic_point_scores(
    answer: str,
    points: list[str],
    embedder: LocalEmbedder,
    *,
    threshold: float,
) -> tuple[dict[str, float], float]:
    """Score each expected point against the closest answer sentence."""
    if not points:
        return {}, 1.0
    sentences = answer_sentences(answer)
    sentence_vectors = embedder.embed_documents(sentences, show_progress_bar=False)
    point_vectors = [embedder.embed_query(point) for point in points]
    scores: dict[str, float] = {}
    for point, vector in zip(points, point_vectors, strict=True):
        best = max(
            sum(left * right for left, right in zip(vector, sentence, strict=True))
            for sentence in sentence_vectors
        )
        scores[point] = float(best)
    return scores, sum(scores.values()) / len(scores)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate grounded EEG RAG answers.")
    parser.add_argument("--dataset", type=Path, default=Path("data/eval/qa_set.jsonl"))
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Evidence chunks sent to Ollama (smaller than retrieval evaluation by default)",
    )
    parser.add_argument("--id", dest="case_ids", action="append", help="Evaluate only this case ID")
    parser.add_argument(
        "--include-three-paper-stress",
        action="store_true",
        help="Include three-or-more-paper comparison cases in the primary metrics",
    )
    parser.add_argument("--offset", type=int, default=0, help="Start index in selected cases")
    parser.add_argument("--case-limit", type=int, default=None, help="Maximum cases to evaluate")
    parser.add_argument("--output", type=Path, help="Append one JSON result per completed case")
    parser.add_argument(
        "--semantic-threshold",
        type=float,
        default=0.35,
        help="Minimum embedding cosine similarity for an expected answer point",
    )
    parser.add_argument(
        "--experiment-output",
        type=Path,
        help="Append configuration and aggregate metrics to a JSONL experiment log",
    )
    args = parser.parse_args()

    settings = Settings()
    embedder = LocalEmbedder(settings.embedding_model)
    service = RAGService(
        embedder=embedder,
        store=QdrantVectorStore(url=settings.qdrant_url, collection_name=settings.collection_name),
        provider=OllamaProvider(
            base_url=settings.ollama_url,
            model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
        ),
        min_retrieval_score=settings.min_retrieval_score,
        lexical_weight=settings.lexical_weight,
    )

    cases = load_cases(args.dataset)
    stress_cases = [case for case in cases if len(case.get("expected_documents", [])) >= 3]
    if not args.include_three_paper_stress and not args.case_ids:
        cases = [case for case in cases if len(case.get("expected_documents", [])) < 3]
        print(f"Excluded {len(stress_cases)} three-paper stress cases from primary metrics")
    if args.case_ids:
        selected = set(args.case_ids)
        cases = [case for case in cases if case["id"] in selected]
    cases = cases[args.offset : args.offset + args.case_limit if args.case_limit is not None else None]
    if not cases:
        raise SystemExit("No evaluation cases selected")

    completed_ids: set[str] = set()
    if args.output and args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                completed_ids.add(str(json.loads(line)["id"]))
        cases = [case for case in cases if str(case["id"]) not in completed_ids]
    if not cases:
        print("All selected cases already have results")
        return
    passed = 0
    case_results: list[dict[str, object]] = []
    for case in cases:
        answer_limit = int(case.get("answer_limit", args.limit or settings.retrieval_limit))
        answer = service.ask(str(case["question"]), limit=answer_limit)
        text = normalise(answer.answer)
        expected_refusal = bool(case.get("expected_insufficient_evidence", False))
        points = [normalise(str(point)) for point in case.get("expected_answer_points", [])]
        missing_points = [point for point in points if point not in text]
        semantic_scores, semantic_score = semantic_point_scores(
            answer.answer,
            points,
            embedder,
            threshold=args.semantic_threshold,
        )
        semantic_missing = [
            point
            for point, score in semantic_scores.items()
            if point not in text and score < args.semantic_threshold
        ]
        semantic_points_ok = not semantic_missing
        points_ok = answer.insufficient_evidence if expected_refusal else semantic_points_ok
        citations_ok = validate_answer_citations(answer.answer, answer.sources)
        passed_case = (
            answer.insufficient_evidence
            if expected_refusal
            else points_ok and citations_ok and not answer.insufficient_evidence
        )
        passed += int(passed_case)
        case_results.append(
            {
                "id": case["id"],
                "passed": passed_case,
                "expected_refusal": expected_refusal,
                "points_ok": points_ok,
                "semantic_points_ok": semantic_points_ok,
                "semantic_score": semantic_score,
                "semantic_point_scores": semantic_scores,
                "citations_ok": citations_ok,
                "insufficient_evidence": answer.insufficient_evidence,
                "missing_points": missing_points,
            }
        )
        status = "PASS" if passed_case else "FAIL"
        print(
            f"[{status}] {case['id']} points={points_ok} semantic={semantic_points_ok} "
            f"score={semantic_score:.3f} citations={citations_ok}"
            + (f" missing={missing_points}" if missing_points else "")
        )
        if not passed_case:
            print(f"  answer: {answer.answer[:500]}")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("a", encoding="utf-8") as file:
                json.dump(
                    {
                        "id": case["id"],
                        "passed": passed_case,
                        "points_ok": points_ok,
                        "semantic_points_ok": semantic_points_ok,
                        "semantic_score": semantic_score,
                        "semantic_point_scores": semantic_scores,
                        "citations_ok": citations_ok,
                        "insufficient_evidence": answer.insufficient_evidence,
                        "missing_points": missing_points,
                    },
                    file,
                    ensure_ascii=False,
                )
                file.write("\n")

    print(f"Answer quality: {passed}/{len(cases)} ({passed / len(cases):.1%})")
    mean_semantic_score = sum(float(item["semantic_score"]) for item in case_results) / len(case_results)
    print(f"Mean semantic score: {mean_semantic_score:.4f}")
    if args.experiment_output:
        args.experiment_output.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "task": "answer_quality",
            "dataset": str(args.dataset),
            "cases": len(cases),
            "excluded_three_paper_stress_cases": 0 if args.include_three_paper_stress else len(stress_cases),
            "config": {
                "embedding_model": settings.embedding_model,
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
                "retrieval_limit": settings.retrieval_limit,
                "answer_limit": args.limit,
                "semantic_threshold": args.semantic_threshold,
                "min_retrieval_score": settings.min_retrieval_score,
                "lexical_weight": settings.lexical_weight,
                "ollama_model": settings.ollama_model,
                "include_three_paper_stress": args.include_three_paper_stress,
            },
            "metrics": {
                "answer_quality": passed / len(cases),
                "mean_semantic_score": mean_semantic_score,
                "passed": passed,
                "refusal_cases": sum(1 for item in case_results if item["expected_refusal"]),
            },
            "cases_detail": case_results,
        }
        with args.experiment_output.open("a", encoding="utf-8") as file:
            json.dump(record, file, ensure_ascii=False)
            file.write("\n")
        print(f"Experiment record appended to {args.experiment_output}")


if __name__ == "__main__":
    main()
