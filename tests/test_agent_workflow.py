from app.agent_workflow import AgentAnswerWorkflow, ConstrainedAgentWorkflow
from app.metadata import PaperMetadataStore, metadata_from_row


class FakeTools:
    default_limit = 6

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []
        self.compare_limits: list[int] = []

    def search_paper_metadata(self, query: str, *, limit: int) -> list[dict[str, object]]:
        self.calls.append(("metadata", query))
        return [{"document": "heegnet.pdf", "title": "HEEGNet"}]

    def retrieve_evidence(self, query: str, **kwargs: object) -> dict[str, object]:
        self.calls.append(("evidence", kwargs.get("document_name")))
        document = str(kwargs.get("document_name") or "heegnet.pdf")
        return {
            "query": query,
            "limit": kwargs.get("limit"),
            "evidence": [
                {
                    "document": document,
                    "page": 2,
                    "chunk_id": "chunk-1",
                    "score": 0.8,
                    "text": f"{document} uses domain alignment.",
                }
            ],
            "timings": {"total_ms": 1.0},
        }

    def compare_papers(self, question: str, names: list[str], **kwargs: object) -> dict[str, object]:
        self.calls.append(("compare", names))
        self.compare_limits.append(int(kwargs["limit_per_paper"]))
        return {
            "question": question,
            "papers": [
                {
                    "document": name,
                    "evidence": [
                        {
                            "document": name,
                            "page": 1,
                            "chunk_id": f"{name}-chunk",
                            "score": 0.8,
                            "text": f"{name} uses domain alignment.",
                        }
                    ],
                }
                for name in names
            ],
            "missing_documents": [],
        }


class FakeProvider:
    def __init__(self, draft: str) -> None:
        self.draft = draft
        self.repair_calls = 0

    def answer(self, *, question: str, context: str) -> str:
        return self.draft

    def answer_source(self, *, question: str, document: str, context: str) -> str:
        return f"Source: {document}\n- {document} uses domain alignment [Evidence 1]."

    def synthesize_multi_hop(self, *, question: str, source_notes: str) -> str:
        return (
            "Question:\nCompare HEEGNet and LATTE.\n\n"
            "Papers considered:\n- heegnet.pdf\n- latte-hyperbolic.pdf\n\n"
            "Per-paper evidence:\n"
            "- HEEGNet uses domain alignment [Evidence 1].\n"
            "- LATTE uses domain alignment [Evidence 2].\n\n"
            "Shared findings:\n- Both use domain alignment [Evidence 1] [Evidence 2].\n\n"
            "Key differences:\n- None established from the evidence.\n\n"
            "Limitations / insufficient evidence:\n- None identified.\n\n"
            "Sources:\n- Evidence 1 and Evidence 2."
        )

    def repair_answer(self, *, question: str, context: str, draft: str, failures: list[str]) -> str:
        self.repair_calls += 1
        return "HEEGNet uses domain alignment [Evidence 1]."


class PartialSummaryProvider(FakeProvider):
    def answer_source(self, *, question: str, document: str, context: str) -> str:
        if "heegnet" in document.lower():
            return f"Source: {document}\n- Evidence is insufficient for the requested aspect."
        return super().answer_source(question=question, document=document, context=context)


class LimitedComparisonProvider(FakeProvider):
    def answer_source(self, *, question: str, document: str, context: str) -> str:
        if "latte" in document.lower():
            return "Evidence is insufficient for the requested aspect."
        return "- HEEGNet uses domain alignment [Evidence 1]."

    def answer_related_mechanism(self, *, question: str, document: str, context: str) -> str:
        return "- LATTE uses domain alignment [Evidence 1]."


def make_workflow() -> ConstrainedAgentWorkflow:
    metadata = PaperMetadataStore(
        [
            metadata_from_row({"title": "HEEGNet", "file": "heegnet.pdf"}),
            metadata_from_row({"title": "LATTE", "file": "latte-hyperbolic.pdf"}),
        ]
    )
    return ConstrainedAgentWorkflow(FakeTools(), metadata)  # type: ignore[arg-type]


def test_single_question_uses_metadata_then_evidence() -> None:
    run = make_workflow().run("What is domain alignment?", retrieval_mode="single")

    assert run["route"]["mode"] == "single"
    assert run["comparison"] is None
    assert run["evidence"]["evidence"]
    assert run["steps"] == [
        "search_paper_metadata: candidate context",
        "retrieve_evidence: single source",
        "route complete",
    ]


def test_two_named_papers_use_fixed_quota_comparison() -> None:
    bounded_workflow = make_workflow()
    run = bounded_workflow.run("Compare HEEGNet and LATTE", limit=6)

    assert run["route"]["mode"] == "multi_hop"
    assert [paper["document"] for paper in run["comparison"]["papers"]] == [
        "heegnet.pdf",
        "latte-hyperbolic.pdf",
    ]
    assert run["evidence"] is None
    assert run["steps"] == ["compare_papers: fixed per-paper quota", "route complete"]
    assert bounded_workflow.tools.compare_limits == [3]


def test_empty_question_is_rejected() -> None:
    try:
        make_workflow().run("  ")
    except ValueError as error:
        assert "question" in str(error)
    else:
        raise AssertionError("empty question should fail")


def test_answer_workflow_generates_and_validates_single_answer() -> None:
    bounded_workflow = make_workflow()
    answer_workflow = AgentAnswerWorkflow(
        bounded_workflow,
        FakeProvider("HEEGNet uses domain alignment [Evidence 1]."),
        min_retrieval_score=0.4,
    )

    result = answer_workflow.answer("What is domain alignment?", retrieval_mode="single")

    assert result["insufficient_evidence"] is False
    assert result["repair_attempted"] is False
    assert result["sources"][0]["document"] == "heegnet.pdf"


def test_answer_workflow_repairs_an_uncited_draft_once() -> None:
    provider = FakeProvider("The paper uses a decoder without a citation.")
    answer_workflow = AgentAnswerWorkflow(make_workflow(), provider, min_retrieval_score=0.4)

    result = answer_workflow.answer("What is domain alignment?", retrieval_mode="single")

    assert result["insufficient_evidence"] is False
    assert result["repair_attempted"] is True
    assert provider.repair_calls == 1
    assert result["generation_trace"]["initial_validation_failures"]
    assert result["generation_trace"]["repaired_draft"]


def test_langgraph_repair_branch_runs_once() -> None:
    workflow = AgentAnswerWorkflow(
        make_workflow(),
        FakeProvider("The paper uses a decoder without a citation."),
        min_retrieval_score=0.4,
    )
    nodes = [
        next(iter(update))
        for update in workflow.graph.stream(
            {"question": "What is domain alignment?", "retrieval_mode": "single"},
            stream_mode="updates",
        )
    ]
    assert nodes == ["retrieve", "generate", "validate", "repair", "finish"]


def test_langgraph_insufficient_evidence_skips_generation() -> None:
    workflow = AgentAnswerWorkflow(
        make_workflow(), FakeProvider("unused"), min_retrieval_score=0.95
    )
    nodes = [
        next(iter(update))
        for update in workflow.graph.stream(
            {"question": "What is domain alignment?", "retrieval_mode": "single"},
            stream_mode="updates",
        )
    ]
    assert nodes == ["retrieve", "finish"]


def test_answer_workflow_uses_per_paper_evidence_for_comparison() -> None:
    answer_workflow = AgentAnswerWorkflow(make_workflow(), FakeProvider("unused"), min_retrieval_score=0.4)

    result = answer_workflow.answer("Compare HEEGNet and LATTE", limit=6)

    assert result["route"]["mode"] == "multi_hop"
    assert len(result["sources"]) == 2
    assert result["insufficient_evidence"] is False


def test_summary_keeps_partial_results_when_one_source_declines() -> None:
    answer_workflow = AgentAnswerWorkflow(
        make_workflow(),
        PartialSummaryProvider("unused"),
        min_retrieval_score=0.4,
    )

    result = answer_workflow.answer("Summarize HEEGNet, LATTE, and HyBRA", limit=6)

    assert result["insufficient_evidence"] is False
    assert result["partial_evidence"] is True
    assert result["unsupported_documents"] == ["heegnet.pdf"]


def test_comparison_keeps_related_evidence_when_one_dimension_is_limited() -> None:
    answer_workflow = AgentAnswerWorkflow(
        make_workflow(),
        LimitedComparisonProvider("unused"),
        min_retrieval_score=0.4,
    )

    result = answer_workflow.answer("Compare HEEGNet and LATTE", limit=6)

    assert result["insufficient_evidence"] is False
    assert result["citation_validated"] is True
    assert result["limited_documents"] == ["latte-hyperbolic.pdf"]
    assert "Comparison limitation:" in result["answer"]
