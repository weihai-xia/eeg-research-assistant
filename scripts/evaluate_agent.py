"""Evaluate the bounded Agent workflow and its evidence-safety guarantees."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from app.agent_tools import ResearchTools
from app.agent_workflow import AgentAnswerWorkflow, build_workflow
from app.config import Settings
from app.embeddings import LocalEmbedder
from app.metadata import load_default_metadata
from app.ollama_provider import OllamaProvider
from app.vector_store import QdrantVectorStore


def load_cases(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _evidence_documents(trace: dict[str, object]) -> list[str]:
    documents: list[str] = []
    evidence = trace.get("evidence")
    if isinstance(evidence, dict):
        documents.extend(str(item["document"]) for item in evidence.get("evidence", []))
    comparison = trace.get("comparison")
    if isinstance(comparison, dict):
        for paper in comparison.get("papers", []):
            documents.extend(str(item["document"]) for item in paper.get("evidence", []))
    return documents


def _tool_names(steps: list[str]) -> list[str]:
    return [step.split(":", 1)[0] for step in steps if ":" in step]


def evaluate_case(
    case: dict[str, object],
    *,
    workflow: object,
    answer_workflow: AgentAnswerWorkflow | None,
    plan_only: bool,
    max_steps: int,
) -> dict[str, object]:
    question = str(case["question"])
    trace = workflow.run(question)  # type: ignore[attr-defined]
    route_ok = trace["route"]["mode"] == case["expected_route"]
    tools = _tool_names(trace["steps"])
    expected_tools = [str(item) for item in case.get("expected_tools", [])]
    tools_ok = all(tool in tools for tool in expected_tools)
    no_unexpected_tools = len(tools) <= max_steps
    duplicate_tools = len(tools) != len(set(tools))

    documents = _evidence_documents(trace)
    actual_documents = set(documents)
    allowed_documents = {str(item) for item in case.get("allowed_documents", [])}
    required_documents = {str(item) for item in case.get("required_documents", [])}
    document_scope_ok = not allowed_documents or actual_documents <= allowed_documents
    required_scope_ok = required_documents <= actual_documents
    min_per_document = int(case.get("min_evidence_per_document", 0))
    coverage_ok = all(documents.count(document) >= min_per_document for document in required_documents)

    answer_result: dict[str, object] | None = None
    if not plan_only:
        assert answer_workflow is not None
        answer_result = answer_workflow.answer(question)
    expected_refusal = bool(case.get("expected_insufficient_evidence", False))
    if plan_only:
        refusal_ok: bool | None = None
        citation_ok: bool | None = None
    else:
        refusal_ok = bool(answer_result["insufficient_evidence"]) == expected_refusal
        citation_ok = bool(answer_result["citation_validated"])
    passed = all(
        (
            route_ok,
            tools_ok,
            no_unexpected_tools,
            not duplicate_tools,
            document_scope_ok,
            required_scope_ok,
            coverage_ok,
            True if plan_only else bool(refusal_ok and citation_ok),
        )
    )
    return {
        "id": case["id"],
        "passed": passed,
        "route_ok": route_ok,
        "tools_ok": tools_ok,
        "tool_names": tools,
        "loop_safe": no_unexpected_tools and not duplicate_tools,
        "document_scope_ok": document_scope_ok,
        "required_scope_ok": required_scope_ok,
        "coverage_ok": coverage_ok,
        "refusal_ok": refusal_ok,
        "citation_support_ok": citation_ok,
        "actual_documents": sorted(actual_documents),
        "answer": answer_result["answer"] if answer_result else None,
        "generation_trace": answer_result["generation_trace"] if answer_result else None,
        "graph_trace": answer_result["graph_trace"] if answer_result else trace.get("graph_trace"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate bounded EEG research Agent behavior.")
    parser.add_argument("--dataset", type=Path, default=Path("data/eval/agent_qa_set.jsonl"))
    parser.add_argument("--plan-only", action="store_true", help="Skip Ollama and evaluate routing/tool safety only")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--case-limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("data/eval/agent_results.jsonl"))
    parser.add_argument("--max-steps", type=int, default=4)
    args = parser.parse_args()

    settings = Settings()
    embedder = LocalEmbedder(settings.embedding_model)
    store = QdrantVectorStore(url=settings.qdrant_url, collection_name=settings.collection_name)
    metadata = load_default_metadata()
    tools = ResearchTools(
        embedder=embedder,
        store=store,
        lexical_weight=settings.lexical_weight,
        default_limit=settings.retrieval_limit,
        metadata_store=metadata,
    )
    workflow = build_workflow(
        tools=tools,
        metadata=metadata,
        comparison_chunks_per_paper=settings.agent_comparison_chunks_per_paper,
        summary_chunks_per_paper=settings.agent_summary_chunks_per_paper,
    )
    answer_workflow = None
    if not args.plan_only:
        answer_workflow = AgentAnswerWorkflow(
            workflow,
            OllamaProvider(
                base_url=settings.ollama_url,
                model=settings.ollama_model,
                timeout_seconds=settings.ollama_timeout_seconds,
            ),
            min_retrieval_score=settings.min_retrieval_score,
        )

    cases = load_cases(args.dataset)
    cases = cases[args.offset : args.offset + args.case_limit if args.case_limit is not None else None]
    if not cases:
        raise SystemExit("No evaluation cases selected")

    results: list[dict[str, object]] = []
    for case in cases:
        result = evaluate_case(
            case,
            workflow=workflow,
            answer_workflow=answer_workflow,
            plan_only=args.plan_only,
            max_steps=args.max_steps,
        )
        results.append(result)
        print(
            f"[{ 'PASS' if result['passed'] else 'FAIL' }] {result['id']} "
            f"route={result['route_ok']} tools={result['tools_ok']} "
            f"scope={result['document_scope_ok'] and result['required_scope_ok']} "
            f"coverage={result['coverage_ok']} refusal={result['refusal_ok']} "
            f"citations={result['citation_support_ok']}"
        )
        if not result["passed"] and result["answer"]:
            print(f"  answer: {str(result['answer'])[:400]}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False)
            file.write("\n")

    passed = sum(bool(result["passed"]) for result in results)
    metrics = {
        "route_accuracy": sum(bool(result["route_ok"]) for result in results) / len(results),
        "tool_policy": sum(bool(result["tools_ok"]) for result in results) / len(results),
        "document_scope": sum(bool(result["document_scope_ok"] and result["required_scope_ok"]) for result in results) / len(results),
        "source_coverage": sum(bool(result["coverage_ok"]) for result in results) / len(results),
        "loop_safety": sum(bool(result["loop_safe"]) for result in results) / len(results),
        "refusal_accuracy": None if args.plan_only else sum(bool(result["refusal_ok"]) for result in results) / len(results),
        "citation_support": None if args.plan_only else sum(bool(result["citation_support_ok"]) for result in results) / len(results),
    }
    print(f"Agent quality: {passed}/{len(results)} ({passed / len(results):.1%})")
    print("Agent metrics:", json.dumps(metrics, sort_keys=True))
    summary = {
        "timestamp": datetime.now(UTC).isoformat(),
        "dataset": str(args.dataset),
        "plan_only": args.plan_only,
        "cases": len(results),
        "passed": passed,
        "metrics": metrics,
        "failure_ids": [result["id"] for result in results if not result["passed"]],
    }
    summary_path = args.output.with_name(args.output.stem + "_summary.jsonl")
    with summary_path.open("a", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False)
        file.write("\n")
    raise SystemExit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
