from app.agent_workflow import ConstrainedAgentWorkflow
from app.metadata import PaperMetadataStore, metadata_from_row


class FakeTools:
    default_limit = 6

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def search_paper_metadata(self, query: str, *, limit: int) -> list[dict[str, object]]:
        self.calls.append(("metadata", query))
        return [{"document": "heegnet.pdf", "title": "HEEGNet"}]

    def retrieve_evidence(self, query: str, **kwargs: object) -> dict[str, object]:
        self.calls.append(("evidence", kwargs.get("document_name")))
        return {
            "query": query,
            "limit": kwargs.get("limit"),
            "evidence": [
                {
                    "document": str(kwargs.get("document_name") or "heegnet.pdf"),
                    "page": 2,
                    "chunk_id": "chunk-1",
                    "score": 0.8,
                    "text": "Evidence",
                }
            ],
            "timings": {"total_ms": 1.0},
        }

    def compare_papers(self, question: str, names: list[str], **kwargs: object) -> dict[str, object]:
        self.calls.append(("compare", names))
        return {"question": question, "papers": [{"document": name} for name in names]}


def workflow() -> ConstrainedAgentWorkflow:
    metadata = PaperMetadataStore(
        [
            metadata_from_row({"title": "HEEGNet", "file": "heegnet.pdf"}),
            metadata_from_row({"title": "LATTE", "file": "latte-hyperbolic.pdf"}),
        ]
    )
    return ConstrainedAgentWorkflow(FakeTools(), metadata)  # type: ignore[arg-type]


def test_single_question_uses_metadata_then_evidence() -> None:
    run = workflow().run("What is domain alignment?", retrieval_mode="single")

    assert run["route"]["mode"] == "single"
    assert run["comparison"] is None
    assert run["evidence"]["evidence"]
    assert run["steps"] == [
        "search_paper_metadata: candidate context",
        "retrieve_evidence: single source",
        "route complete",
    ]


def test_two_named_papers_use_fixed_quota_comparison() -> None:
    run = workflow().run("Compare HEEGNet and LATTE", limit=6)

    assert run["route"]["mode"] == "multi_hop"
    assert run["comparison"]["papers"] == [
        {"document": "heegnet.pdf"},
        {"document": "latte-hyperbolic.pdf"},
    ]
    assert run["evidence"] is None
    assert run["steps"] == ["compare_papers: fixed per-paper quota", "route complete"]


def test_empty_question_is_rejected() -> None:
    try:
        workflow().run("  ")
    except ValueError as error:
        assert "question" in str(error)
    else:
        raise AssertionError("empty question should fail")
