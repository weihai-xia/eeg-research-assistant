from app.models import SearchResult
from app.rag import (
    RAGService,
    answer_declines,
    citation_support_details,
    format_evidence,
    validate_answer_citations,
)
from app.retrieval import rerank


class FakeEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class FakeStore:
    def __init__(self, sources: list[SearchResult]) -> None:
        self.sources = sources

    def search(
        self,
        query_vector: list[float],
        *,
        limit: int,
        document_name: str | None = None,
    ) -> list[SearchResult]:
        return self.sources[:limit]


class FakeProvider:
    def __init__(self) -> None:
        self.context = ""

    def answer(self, *, question: str, context: str) -> str:
        self.context = context
        return "HEEGNet uses an alignment module [Evidence 1]."


class DecliningProvider(FakeProvider):
    def answer(self, *, question: str, context: str) -> str:
        return "The evidence is insufficient to determine this."


class UncitedProvider(FakeProvider):
    def answer(self, *, question: str, context: str) -> str:
        return "HEEGNet aligns domains with an alignment module."


class InvalidCitationProvider(FakeProvider):
    def answer(self, *, question: str, context: str) -> str:
        return "The method is described in the paper [Evidence 99]."


def source(score: float = 0.8) -> SearchResult:
    return SearchResult(
        chunk_id="chunk-001",
        document_name="HEEGNet.pdf",
        page_number=6,
        score=score,
        text="HEEGNet uses a domain-specific alignment module.",
    )


def test_rerank_promotes_lexically_matching_chunk() -> None:
    generic = SearchResult(
        chunk_id="generic",
        document_name="paper.pdf",
        page_number=1,
        score=0.82,
        text="This paper reports broad experimental results.",
    )
    specific = SearchResult(
        chunk_id="specific",
        document_name="paper.pdf",
        page_number=2,
        score=0.78,
        text="At test time, moment alignment normalizes domain statistics.",
    )

    ranked = rerank("Which moment alignment is used at test time?", [generic, specific], limit=2)

    assert ranked[0].chunk_id == "specific"


def test_format_evidence_keeps_backend_citation_metadata() -> None:
    evidence = format_evidence([source()])

    assert "Document: HEEGNet.pdf" in evidence
    assert "Page: 6" in evidence
    assert "Chunk ID: chunk-001" in evidence


def test_rag_returns_sources_from_retriever_not_provider() -> None:
    provider = FakeProvider()
    service = RAGService(
        embedder=FakeEmbedder(),
        store=FakeStore([source()]),
        provider=provider,
        min_retrieval_score=0.35,
    )

    result = service.ask("How does HEEGNet align domains?", limit=5)

    assert result.answer == "HEEGNet uses an alignment module [Evidence 1]."
    assert result.sources == [source()]
    assert result.insufficient_evidence is False
    assert "Document: HEEGNet.pdf" in provider.context


def test_rag_declines_low_scoring_evidence_without_calling_llm() -> None:
    provider = FakeProvider()
    service = RAGService(
        embedder=FakeEmbedder(),
        store=FakeStore([source(score=0.2)]),
        provider=provider,
        min_retrieval_score=0.35,
    )

    result = service.ask("Unsupported question", limit=5)

    assert result.insufficient_evidence is True
    assert provider.context == ""


def test_model_decline_is_reflected_in_api_state() -> None:
    service = RAGService(
        embedder=FakeEmbedder(),
        store=FakeStore([source()]),
        provider=DecliningProvider(),
        min_retrieval_score=0.35,
    )

    result = service.ask("What is unsupported?", limit=5)

    assert result.insufficient_evidence is True


def test_answer_declines_detects_explicit_refusal_only() -> None:
    assert answer_declines("The evidence is insufficient to determine this.")
    assert not answer_declines("The evidence supports this conclusion [Evidence 1].")


def test_citation_validation_requires_in_range_evidence_labels() -> None:
    assert validate_answer_citations("Supported claim [Evidence 1].", evidence_count=2)
    assert not validate_answer_citations("Supported claim.", evidence_count=2)
    assert not validate_answer_citations("Supported claim [Evidence 3].", evidence_count=2)
    assert validate_answer_citations("The evidence is insufficient.", evidence_count=2)


def test_citation_validation_checks_content_support() -> None:
    supported, failures = citation_support_details(
        "HEEGNet uses an alignment module [Evidence 1].", [source()]
    )
    assert supported
    assert failures == []

    unsupported, failures = citation_support_details(
        "The model uses a recurrent language decoder with 99% accuracy [Evidence 1].",
        [source()],
    )
    assert not unsupported
    assert failures


def test_uncited_model_answer_is_withheld() -> None:
    service = RAGService(
        embedder=FakeEmbedder(),
        store=FakeStore([source()]),
        provider=UncitedProvider(),
        min_retrieval_score=0.35,
    )

    result = service.ask("How does HEEGNet align domains?", limit=5)

    assert result.insufficient_evidence is True
    assert "did not contain valid references" in result.answer


def test_out_of_range_model_citation_is_withheld() -> None:
    service = RAGService(
        embedder=FakeEmbedder(),
        store=FakeStore([source()]),
        provider=InvalidCitationProvider(),
        min_retrieval_score=0.35,
    )

    result = service.ask("How does HEEGNet align domains?", limit=5)

    assert result.insufficient_evidence is True
    assert "did not contain valid references" in result.answer
