"""Small domain objects passed between Milestone 1 components."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PageText:
    document_name: str
    source_path: str
    page_number: int
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document_name: str
    source_path: str
    page_number: int
    chunk_index: int
    text: str


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    document_name: str
    page_number: int
    score: float
    text: str
    final_score: float | None = None

    @property
    def relevance_score(self) -> float:
        """Return the hybrid reranking score when available."""
        return self.final_score if self.final_score is not None else self.score


@dataclass(frozen=True)
class RAGAnswer:
    answer: str
    sources: list[SearchResult]
    insufficient_evidence: bool
