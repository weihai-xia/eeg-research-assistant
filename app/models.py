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


@dataclass(frozen=True)
class RAGAnswer:
    answer: str
    sources: list[SearchResult]
    insufficient_evidence: bool
