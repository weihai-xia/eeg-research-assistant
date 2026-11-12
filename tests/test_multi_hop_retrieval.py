from app.models import SearchResult
from app.paper_registry import resolve_requested_papers
from app.query_router import route_query
from app.rag import RAGService, _multi_hop_source_failures, _required_document_coverage
from app.retrieval import search_multi_hop


class FakeEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class PerDocumentStore:
    def __init__(self) -> None:
        self.by_document = {
            "ICLR-2026-heegnet-hyperbolic-embeddings-for-eeg-Paper-Conference.pdf": [
                _source("h-1", "ICLR-2026-heegnet-hyperbolic-embeddings-for-eeg-Paper-Conference.pdf", 0.9),
                _source("h-2", "ICLR-2026-heegnet-hyperbolic-embeddings-for-eeg-Paper-Conference.pdf", 0.8),
            ],
            "latte-hyperbolic-lorentz-attention-for-cross-subject-eeg-classification.pdf": [
                _source("l-1", "latte-hyperbolic-lorentz-attention-for-cross-subject-eeg-classification.pdf", 0.95),
                _source("l-2", "latte-hyperbolic-lorentz-attention-for-cross-subject-eeg-classification.pdf", 0.85),
            ],
        }

    def list_documents(self) -> list[dict[str, int | str]]:
        return [{"document": name, "chunks": len(items), "pages": 2} for name, items in self.by_document.items()]

    def search(self, query_vector: list[float], *, limit: int, document_name: str | None = None) -> list[SearchResult]:
        return self.by_document.get(document_name or "", [])[:limit]


def _source(chunk_id: str, document_name: str, score: float) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        document_name=document_name,
        page_number=1,
        score=score,
        text="domain alignment evidence",
    )


def test_registry_resolves_named_papers_to_indexed_filenames() -> None:
    documents = [
        "latte-hyperbolic-lorentz-attention-for-cross-subject-eeg-classification.pdf",
        "ICLR-2026-heegnet-hyperbolic-embeddings-for-eeg-Paper-Conference.pdf",
    ]
    resolved = resolve_requested_papers("Compare HEEGNet and LATTE.", documents)

    assert [(item.key, item.document_name) for item in resolved] == [
        ("heegnet", documents[1]),
        ("latte", documents[0]),
    ]


def test_router_uses_summary_for_three_named_papers() -> None:
    route = route_query("Compare HEEGNet, LATTE, and HyBRA.")

    assert route.mode == "multi_summary"


def test_router_keeps_two_named_papers_on_comparison_path() -> None:
    route = route_query("Compare HEEGNet and LATTE.")

    assert route.mode == "multi_hop"


def test_multi_hop_reserves_evidence_for_every_requested_paper() -> None:
    results = search_multi_hop(
        "Compare HEEGNet and LATTE domain alignment.",
        embedder=FakeEmbedder(),
        store=PerDocumentStore(),
        limit=4,
    )

    assert len(results) == 4
    assert {item.document_name for item in results} == {
        "ICLR-2026-heegnet-hyperbolic-embeddings-for-eeg-Paper-Conference.pdf",
        "latte-hyperbolic-lorentz-attention-for-cross-subject-eeg-classification.pdf",
    }


def test_three_paper_summary_reserves_two_chunks_per_paper() -> None:
    heegnet = "ICLR-2026-heegnet-hyperbolic-embeddings-for-eeg-Paper-Conference.pdf"
    latte = "latte-hyperbolic-lorentz-attention-for-cross-subject-eeg-classification.pdf"
    hybra = "hybra-eeg-hyperbolic-global-local-brain-region-aggregation-for-self-supervised-eeg.pdf"
    store = PerDocumentStore()
    store.by_document = {
        heegnet: [_source("h-1", heegnet, 0.9), _source("h-2", heegnet, 0.8)],
        latte: [_source("l-1", latte, 0.9), _source("l-2", latte, 0.8)],
        hybra: [_source("y-1", hybra, 0.9), _source("y-2", hybra, 0.8)],
    }

    results = search_multi_hop(
        "Summarize HEEGNet, LATTE, and HyBRA.",
        embedder=FakeEmbedder(),
        store=store,
        limit=6,
    )

    assert len(results) == 6
    assert {item.document_name: sum(result.document_name == item.document_name for result in results) for item in results} == {
        heegnet: 2,
        latte: 2,
        hybra: 2,
    }


def test_coverage_reports_a_named_paper_missing_from_retrieval() -> None:
    documents = [
        "ICLR-2026-heegnet-hyperbolic-embeddings-for-eeg-Paper-Conference.pdf",
        "latte-hyperbolic-lorentz-attention-for-cross-subject-eeg-classification.pdf",
    ]
    sources = [_source("h-1", documents[0], 0.9)]

    covered, missing = _required_document_coverage("Compare HEEGNet and LATTE.", sources, documents)

    assert not covered
    assert missing == ["latte"]


def test_multi_hop_answer_must_cite_every_retrieved_paper() -> None:
    sources = [
        _source("h-1", "HEEGNet.pdf", 0.9),
        _source("l-1", "LATTE.pdf", 0.8),
    ]

    failures = _multi_hop_source_failures("HEEGNet aligns domains [Evidence 1].", sources)

    assert failures == ["missing cited evidence from required source: LATTE.pdf"]


class MultiHopProvider:
    def answer(self, *, question: str, context: str) -> str:
        raise AssertionError("multi-hop flow should use source and synthesis prompts")

    def answer_source(self, *, question: str, document: str, context: str) -> str:
        if "heegnet" in document.lower():
            return "Source: HEEGNet\n- HEEGNet uses moment alignment. [Evidence 1]"
        return "Source: LATTE\n- LATTE uses Lorentz attention. [Evidence 1]"

    def synthesize_multi_hop(self, *, question: str, source_notes: str) -> str:
        assert "[Evidence 1]" in source_notes
        assert "[Evidence 2]" in source_notes
        return (
            "Sources:\n"
            "- HEEGNet uses moment alignment [Evidence 1].\n"
            "- LATTE uses Lorentz attention [Evidence 2].\n\n"
            "Comparison:\n"
            "- HEEGNet uses alignment whereas LATTE uses attention [Evidence 1] [Evidence 2]."
        )


def test_multi_hop_generates_per_source_notes_then_a_cited_synthesis(monkeypatch) -> None:
    import app.rag as rag_module

    heegnet = "ICLR-2026-heegnet-hyperbolic-embeddings-for-eeg-Paper-Conference.pdf"
    latte = "latte-hyperbolic-lorentz-attention-for-cross-subject-eeg-classification.pdf"
    sources = [
        SearchResult("h-1", heegnet, 1, 0.9, "HEEGNet uses moment alignment."),
        SearchResult("l-1", latte, 1, 0.8, "LATTE uses Lorentz attention."),
    ]
    store = PerDocumentStore()
    store.by_document = {heegnet: [sources[0]], latte: [sources[1]]}
    monkeypatch.setattr(rag_module, "search_multi_hop", lambda *args, **kwargs: sources)
    service = RAGService(
        embedder=FakeEmbedder(),
        store=store,
        provider=MultiHopProvider(),
        min_retrieval_score=0.35,
    )

    result = service.ask("Compare HEEGNet and LATTE.", limit=4, retrieval_mode="multi_hop")

    assert result.insufficient_evidence is False
    assert "Comparison:" in result.answer
