from app.models import SearchResult
from app.paper_registry import resolve_requested_papers
from app.rag import _required_document_coverage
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


def test_coverage_reports_a_named_paper_missing_from_retrieval() -> None:
    documents = [
        "ICLR-2026-heegnet-hyperbolic-embeddings-for-eeg-Paper-Conference.pdf",
        "latte-hyperbolic-lorentz-attention-for-cross-subject-eeg-classification.pdf",
    ]
    sources = [_source("h-1", documents[0], 0.9)]

    covered, missing = _required_document_coverage("Compare HEEGNet and LATTE.", sources, documents)

    assert not covered
    assert missing == ["latte"]
