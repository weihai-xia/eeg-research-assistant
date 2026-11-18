"""Stable, deterministic research tools for the future agent workflow.

These tools deliberately stop at evidence collection. They do not call an LLM,
write to Qdrant, or invent paper metadata. That makes them safe to compose in a
LangGraph workflow and straightforward to test independently of Ollama.
"""

from dataclasses import dataclass
from typing import Any

from app.embeddings import LocalEmbedder
from app.metadata import PaperMetadataStore
from app.models import SearchResult
from app.retrieval import SearchTimings, search_with_timings
from app.vector_store import QdrantVectorStore


def _source_dict(source: SearchResult) -> dict[str, Any]:
    """Convert one internal result into a JSON-serializable tool payload."""
    return {
        "document": source.document_name,
        "page": source.page_number,
        "chunk_id": source.chunk_id,
        "score": source.score,
        "hybrid_score": source.relevance_score,
        "text": source.text,
    }


def _timings_dict(timings: SearchTimings) -> dict[str, float]:
    return {
        "embedding_ms": round(timings.embedding_ms, 2),
        "vector_ms": round(timings.vector_ms, 2),
        "bm25_ms": round(timings.bm25_ms, 2),
        "rerank_ms": round(timings.rerank_ms, 2),
        "total_ms": round(timings.total_ms, 2),
    }


@dataclass(frozen=True)
class ResearchTools:
    """Dependency-injected tool collection used by an agent or API handler."""

    embedder: LocalEmbedder
    store: QdrantVectorStore
    lexical_weight: float = 0.5
    default_limit: int = 10
    metadata_store: PaperMetadataStore | None = None

    def retrieve_evidence(
        self,
        query: str,
        *,
        limit: int | None = None,
        document_name: str | None = None,
        document_names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Retrieve ranked evidence and stage timings for one query.

        The return value contains only JSON-compatible values so it can be
        passed directly between graph nodes or returned by a tool adapter.
        """
        effective_limit = limit or self.default_limit
        results, timings = search_with_timings(
            query,
            embedder=self.embedder,
            store=self.store,
            limit=effective_limit,
            document_name=document_name,
            document_names=document_names,
            lexical_weight=self.lexical_weight,
        )
        return {
            "query": query,
            "limit": effective_limit,
            "evidence": [_source_dict(result) for result in results],
            "timings": _timings_dict(timings),
        }

    def search_papers(
        self,
        query: str,
        *,
        limit: int | None = None,
        document_name: str | None = None,
        category: str | None = None,
        year: int | None = None,
        topic: str | None = None,
        task: str | None = None,
        method: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search indexed papers and return compact ranked citations."""
        document_names = None
        if self.metadata_store is not None and any((category, year, topic, task, method)):
            document_names = [
                item.document
                for item in self.metadata_store.search(
                    category=category,
                    year=year,
                    topic=topic,
                    task=task,
                    method=method,
                    limit=10_000,
                )
            ]
            if not document_names:
                return []
        bundle = self.retrieve_evidence(
            query,
            limit=limit,
            document_name=document_name,
            document_names=document_names,
        )
        return [
            {
                key: value
                for key, value in item.items()
                if key != "text"
            }
            for item in bundle["evidence"]
        ]

    def get_paper_metadata(self, document: str) -> dict[str, Any] | None:
        """Return structured metadata for one indexed PDF."""
        if self.metadata_store is None:
            raise RuntimeError("metadata_store is not configured")
        record = self.metadata_store.get(document)
        return record.to_dict() if record is not None else None

    def search_paper_metadata(
        self,
        query: str = "",
        *,
        category: str | None = None,
        year: int | None = None,
        topic: str | None = None,
        task: str | None = None,
        method: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Search the structured paper catalog before reading PDF chunks."""
        if self.metadata_store is None:
            raise RuntimeError("metadata_store is not configured")
        return [
            record.to_dict()
            for record in self.metadata_store.search(
                query,
                category=category,
                year=year,
                topic=topic,
                task=task,
                method=method,
                limit=limit,
            )
        ]

    def compare_papers(
        self,
        question: str,
        paper_names: list[str],
        *,
        limit_per_paper: int = 3,
    ) -> dict[str, Any]:
        """Retrieve a fixed evidence quota independently for each paper.

        This tool does not generate the comparison. A later agent node can use
        the per-paper evidence blocks to produce a cited comparison while
        preserving coverage even when one paper is semantically dominant.
        """
        if not question.strip():
            raise ValueError("question must not be empty")
        if len(paper_names) < 2:
            raise ValueError("compare_papers requires at least two paper names")
        if limit_per_paper < 1:
            raise ValueError("limit_per_paper must be positive")

        catalog = [
            str(item["document"])
            for item in self.store.list_documents()
            if "document" in item
        ]
        by_lower = {name.lower(): name for name in catalog}
        papers: list[dict[str, Any]] = []
        missing: list[str] = []
        for requested in dict.fromkeys(paper_names):
            resolved = by_lower.get(requested.lower())
            if resolved is None:
                missing.append(requested)
                continue
            evidence = self.retrieve_evidence(
                question,
                limit=limit_per_paper,
                document_name=resolved,
            )
            papers.append(
                {
                    "document": resolved,
                    "evidence": evidence["evidence"],
                    "timings": evidence["timings"],
                }
            )
        return {
            "question": question,
            "requested_documents": list(dict.fromkeys(paper_names)),
            "papers": papers,
            "missing_documents": missing,
        }


def search_papers(
    query: str,
    *,
    embedder: LocalEmbedder,
    store: QdrantVectorStore,
    limit: int = 10,
    document_name: str | None = None,
    lexical_weight: float = 0.5,
    metadata_store: PaperMetadataStore | None = None,
) -> list[dict[str, Any]]:
    """Functional wrapper for agent tool registries."""
    return ResearchTools(embedder, store, lexical_weight, limit, metadata_store).search_papers(
        query,
        limit=limit,
        document_name=document_name,
    )


def retrieve_evidence(
    query: str,
    *,
    embedder: LocalEmbedder,
    store: QdrantVectorStore,
    limit: int = 10,
    document_name: str | None = None,
    document_names: list[str] | None = None,
    lexical_weight: float = 0.5,
) -> dict[str, Any]:
    """Functional wrapper returning ranked evidence and retrieval timings."""
    return ResearchTools(embedder, store, lexical_weight, limit).retrieve_evidence(
        query,
        limit=limit,
        document_name=document_name,
        document_names=document_names,
    )


def compare_papers(
    question: str,
    paper_names: list[str],
    *,
    embedder: LocalEmbedder,
    store: QdrantVectorStore,
    limit_per_paper: int = 3,
    lexical_weight: float = 0.5,
) -> dict[str, Any]:
    """Functional wrapper for fixed-quota per-paper evidence retrieval."""
    return ResearchTools(embedder, store, lexical_weight, limit_per_paper).compare_papers(
        question,
        paper_names,
        limit_per_paper=limit_per_paper,
    )
