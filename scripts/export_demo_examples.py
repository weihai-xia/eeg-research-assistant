"""Export five verified Agent answers as static frontend demo data.

This replays evidence retrieval against the current Qdrant index, checks each
cited chunk against its PDF page, and keeps the recorded Ollama answer verbatim.
No LLM call or index mutation is made.
"""

import json
import re
from datetime import UTC, datetime
from pathlib import Path

from app.agent_tools import ResearchTools
from app.agent_workflow import AgentAnswerWorkflow, build_workflow
from app.config import Settings
from app.embeddings import LocalEmbedder
from app.ingestion import normalise_text
from app.metadata import load_default_metadata
from app.rag import citation_support_details
from app.vector_store import QdrantVectorStore

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/eval/agent_qa_set.jsonl"
RESULTS = ROOT / "data/eval/agent_expanded_answers_20261126.jsonl"
OUTPUT = ROOT / "data/demo/examples.json"
CASES = (
    ("agent_single_heegnet", "single_paper"),
    ("agent_single_conformer", "single_paper"),
    ("agent_single_latte_attention", "single_paper"),
    ("agent_compare_heegnet_latte", "limited_comparison"),
    ("agent_negative_stop", "insufficient_evidence"),
)
LABEL_RE = re.compile(r"\[Evidence (\d+)\]")


def _rows(path: Path) -> dict[str, dict]:
    return {row["id"]: row for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() for row in [json.loads(line)]}


def _pdf_text(document: str, page: int, cache: dict[tuple[str, int], str]) -> str:
    key = (document, page)
    if key not in cache:
        import pymupdf

        pdf_path = ROOT / "data/papers" / document
        if not pdf_path.is_file():
            raise FileNotFoundError(f"Indexed PDF unavailable for review: {document}")
        with pymupdf.open(pdf_path) as pdf:
            if not 1 <= page <= len(pdf):
                raise ValueError(f"Page {page} not found in {document}")
            cache[key] = normalise_text(pdf[page - 1].get_text("text"))
    return cache[key]


def export() -> dict:
    settings = Settings()
    metadata = load_default_metadata()
    tools = ResearchTools(
        embedder=LocalEmbedder(settings.embedding_model),
        store=QdrantVectorStore(url=settings.qdrant_url, collection_name=settings.collection_name),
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
    questions, results = _rows(DATASET), _rows(RESULTS)
    page_cache: dict[tuple[str, int], str] = {}
    examples = []

    for case_id, kind in CASES:
        case, recorded = questions[case_id], results[case_id]
        if not recorded["passed"] or not recorded["citation_support_ok"]:
            raise ValueError(f"Recorded evaluation did not pass: {case_id}")
        question, answer = case["question"], recorded["answer"]
        if re.search(r"\[Evidence[^\]]*(?:,|_)\s*[^\]]*\]", answer):
            raise ValueError(f"Answer contains a malformed citation label: {case_id}")
        trace = workflow.run(question)
        if trace["route"]["mode"] != case["expected_route"]:
            raise ValueError(f"Current route differs from recorded evaluation: {case_id}")
        sources = AgentAnswerWorkflow._sources_from_trace(trace)

        generation_trace = recorded.get("generation_trace") or {}
        for document in generation_trace.get("fallback_retrieval_documents", []):
            fallback_query = (
                f"{document} main method architecture mechanism contribution "
                "hyperbolic attention cross-subject EEG classification"
            )
            fallback_bundle = tools.retrieve_evidence(
                fallback_query, limit=2, document_name=document
            )
            existing_ids = {source.chunk_id for source in sources}
            sources.extend(
                source for source in AgentAnswerWorkflow._sources_from_trace(
                    {"evidence": fallback_bundle}
                ) if source.chunk_id not in existing_ids
            )

        labels = sorted({int(value) for value in LABEL_RE.findall(answer)})
        if kind == "insufficient_evidence":
            if labels or not case["expected_insufficient_evidence"]:
                raise ValueError(f"Refusal has unexpected citations: {case_id}")
            evidence = []
        else:
            if not labels or max(labels) > len(sources):
                raise ValueError(f"Citation labels do not match retrieved sources: {case_id}")
            supported, failures = citation_support_details(answer, sources)
            if not supported:
                raise ValueError(f"Citation support failed for {case_id}: {failures}")
            evidence = []
            for label in labels:
                source = sources[label - 1]
                if source.text not in _pdf_text(
                    source.document_name, source.page_number, page_cache
                ):
                    raise ValueError(f"Chunk differs from PDF page: {case_id}, Evidence {label}")
                evidence.append({
                    "label": f"Evidence {label}",
                    "document": source.document_name,
                    "page": source.page_number,
                    "chunk_id": source.chunk_id,
                    "text": source.text,
                })

        examples.append({
            "id": case_id,
            "kind": kind,
            "question": question,
            "answer": answer,
            "route": trace["route"]["mode"],
            "precomputed": True,
            "evidence": evidence,
        })
        print(f"Verified {case_id}: {len(evidence)} cited PDF passages")

    return {
        "schema_version": 1,
        "notice": "Precomputed examples from a real evaluation run; this static demo does not answer new questions.",
        "answer_source": RESULTS.relative_to(ROOT).as_posix(),
        "question_source": DATASET.relative_to(ROOT).as_posix(),
        "evidence_verified_at_utc": datetime.now(UTC).isoformat(),
        "examples": examples,
    }


def main() -> None:
    payload = export()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(payload['examples'])} examples to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
