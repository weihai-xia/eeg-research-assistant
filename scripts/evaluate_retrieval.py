"""Evaluate retrieval against the checked-in EEG question set.

Run from the project root with the Qdrant index available:
``python -m scripts.evaluate_retrieval``
"""

import argparse
import json
import unicodedata
from datetime import UTC, datetime
from pathlib import Path

from app.config import Settings
from app.embeddings import LocalEmbedder
from app.evaluation_policy import select_primary_cases
from app.query_router import route_query
from app.retrieval import search, search_multi_hop
from app.vector_store import QdrantVectorStore


def load_cases(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def is_relevant(result, expected_documents: set[str], expected_pages: set[int]) -> bool:
    """Return whether one result matches the gold document and page."""
    return result.document_name in expected_documents and result.page_number in expected_pages


def documents_covered(
    results, expected_documents: set[str], expected_pages: set[int], *, require_all: bool
) -> bool:
    """Check one or all gold documents, depending on question difficulty."""
    documents_with_gold_page = {
        result.document_name
        for result in results
        if result.document_name in expected_documents and result.page_number in expected_pages
    }
    return expected_documents <= documents_with_gold_page if require_all else bool(documents_with_gold_page)


def contains_keywords(results, keywords: list[str]) -> bool:
    text = unicodedata.normalize("NFKC", "\n".join(result.text for result in results)).lower()
    return all(keyword in text for keyword in keywords)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate EEG paper retrieval.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/eval/qa_set.jsonl"),
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--include-experimental",
        action="store_true",
        help="Include table, numeric, and non-curated comparison cases",
    )
    parser.add_argument(
        "--experiment-output",
        type=Path,
        help="Append configuration and aggregate metrics to a JSONL experiment log",
    )
    parser.add_argument(
        "--ks",
        type=int,
        nargs="+",
        default=[1, 3, 5, 10],
        help="Cutoffs for Recall@k and full evidence Hit@k (default: 1 3 5 10)",
    )
    args = parser.parse_args()

    settings = Settings()
    cases = load_cases(args.dataset)
    original_count = len(cases)
    if not args.include_experimental:
        cases = select_primary_cases(cases)
        print(f"Excluded {original_count - len(cases)} experimental cases from primary metrics")
    embedder = LocalEmbedder(settings.embedding_model)
    store = QdrantVectorStore(url=settings.qdrant_url, collection_name=settings.collection_name)

    ks = sorted(set(args.ks))
    if not ks or ks[0] < 1:
        raise SystemExit("--ks must contain positive integers")
    retrieval_limit = max(args.limit or settings.retrieval_limit, max(ks))
    strict_hits = {k: 0 for k in ks}
    recall_hits = {k: 0 for k in ks}
    all_evidence_hits = {k: 0 for k in ks}
    reciprocal_ranks: list[float] = []
    case_results: list[dict[str, object]] = []
    passed = 0
    for case in cases:
        question = str(case["question"])
        route = route_query(question)
        if route.mode in {"multi_hop", "multi_summary"}:
            results = search_multi_hop(
                question,
                embedder=embedder,
                store=store,
                limit=retrieval_limit,
                lexical_weight=settings.lexical_weight,
            )
        else:
            results = search(
                question,
                embedder=embedder,
                store=store,
                limit=retrieval_limit,
                lexical_weight=settings.lexical_weight,
            )
        expected_documents = set(case["expected_documents"])
        expected_pages = set(case["expected_pages"])
        require_all_documents = bool(case.get("require_all_documents", False))
        keywords = [str(keyword).lower() for keyword in case.get("must_contain", [])]
        relevant_ranks = [
            rank
            for rank, result in enumerate(results, start=1)
            if is_relevant(result, expected_documents, expected_pages)
        ]
        reciprocal_ranks.append(1 / relevant_ranks[0] if relevant_ranks else 0.0)
        document_ok = (
            expected_documents <= {result.document_name for result in results}
            if require_all_documents
            else any(result.document_name in expected_documents for result in results)
        )
        page_ok = documents_covered(
            results, expected_documents, expected_pages, require_all=require_all_documents
        )
        keyword_ok = contains_keywords(results, keywords)
        passed_case = document_ok and page_ok and keyword_ok
        passed += int(passed_case)
        case_results.append(
            {
                "id": case["id"],
                "question": question,
                "expected_documents": sorted(expected_documents),
                "expected_pages": sorted(expected_pages),
                "require_all_documents": require_all_documents,
                "question_type": str(case.get("question_type", "single_paper")),
                "route": route.mode,
                "topics": [str(topic) for topic in case.get("topics", [])],
                "passed": passed_case,
                "top_score": results[0].score if results else 0.0,
                "document": document_ok,
                "page": page_ok,
                "keywords": keyword_ok,
                "first_relevant_rank": relevant_ranks[0] if relevant_ranks else None,
                "top_results": [
                    {
                        "rank": rank,
                        "document": result.document_name,
                        "page": result.page_number,
                        "score": result.score,
                        "relevant": is_relevant(result, expected_documents, expected_pages),
                    }
                    for rank, result in enumerate(results, start=1)
                ],
            }
        )
        for k in ks:
            top_k = results[:k]
            recall_hits[k] += int(
                documents_covered(top_k, expected_documents, expected_pages, require_all=False)
            )
            all_evidence_hits[k] += int(
                documents_covered(
                    top_k, expected_documents, expected_pages, require_all=require_all_documents
                )
            )
            strict_hits[k] += int(
                documents_covered(
                    top_k, expected_documents, expected_pages, require_all=require_all_documents
                )
                and contains_keywords(top_k, keywords)
            )
        status = "PASS" if passed_case else "FAIL"
        top = results[0].score if results else 0.0
        print(
            f"[{status}] {case['id']} score={top:.3f} "
            f"document={document_ok} page={page_ok} keywords={keyword_ok}"
        )

    print(f"Strict retrieval recall@{max(ks)}: {passed}/{len(cases)} ({passed / len(cases):.1%})")
    for k in ks:
        print(
            f"Recall@{k}: {recall_hits[k]}/{len(cases)} ({recall_hits[k] / len(cases):.1%}) | "
            f"All-evidence Recall@{k}: {all_evidence_hits[k]}/{len(cases)} "
            f"({all_evidence_hits[k] / len(cases):.1%}) | "
            f"Hit@{k}: {strict_hits[k]}/{len(cases)} ({strict_hits[k] / len(cases):.1%})"
        )
    print(f"MRR (document+page): {sum(reciprocal_ranks) / len(cases):.4f}")
    if args.experiment_output:
        args.experiment_output.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "task": "retrieval",
            "dataset": str(args.dataset),
            "cases": len(cases),
            "excluded_experimental_cases": 0 if args.include_experimental else original_count - len(cases),
            "gold_papers": len(
                {document for case in cases for document in case["expected_documents"]}
            ),
            "config": {
                "embedding_model": settings.embedding_model,
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
                "retrieval_limit": retrieval_limit,
                "min_retrieval_score": settings.min_retrieval_score,
                "lexical_weight": settings.lexical_weight,
                "ks": ks,
                "include_experimental": args.include_experimental,
            },
            "metrics": {
                "strict_recall_at_max_k": passed / len(cases),
                "recall_at_k": {str(k): recall_hits[k] / len(cases) for k in ks},
                "all_evidence_recall_at_k": {
                    str(k): all_evidence_hits[k] / len(cases) for k in ks
                },
                "hit_at_k": {str(k): strict_hits[k] / len(cases) for k in ks},
                "mrr": sum(reciprocal_ranks) / len(cases),
            },
            "cases_detail": case_results,
        }
        with args.experiment_output.open("a", encoding="utf-8") as file:
            json.dump(record, file, ensure_ascii=False)
            file.write("\n")
        print(f"Experiment record appended to {args.experiment_output}")


if __name__ == "__main__":
    main()
