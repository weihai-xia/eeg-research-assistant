"""Public search use case with a lightweight semantic-plus-lexical reranker."""

import re
import time
import unicodedata
from dataclasses import dataclass, replace

from app.embeddings import LocalEmbedder
from app.models import SearchResult
from app.paper_registry import resolve_requested_papers
from app.vector_store import QdrantVectorStore

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_STOPWORDS = {
    "a", "an", "and", "are", "does", "for", "how", "in", "is", "of", "on",
    "or", "the", "to", "what", "which", "why", "with",
}


def _terms(text: str) -> set[str]:
    normalised = unicodedata.normalize("NFKC", text)
    return {token.lower() for token in _TOKEN_RE.findall(normalised) if token.lower() not in _STOPWORDS}


@dataclass(frozen=True)
class SearchTimings:
    embedding_ms: float
    vector_ms: float
    bm25_ms: float
    rerank_ms: float
    total_ms: float


def rerank(
    query: str,
    candidates: list[SearchResult],
    *,
    limit: int,
    lexical_weight: float = 0.5,
) -> list[SearchResult]:
    """Rerank semantic candidates using lexical coverage as a tie-breaker.

    This is intentionally dependency-free. The original Qdrant score remains in
    each result; reranking only changes ordering and never fabricates metadata.
    """
    query_terms = _terms(query)
    if not query_terms:
        return candidates[:limit]

    def ranking_key(result: SearchResult) -> tuple[float, float]:
        overlap = len(query_terms & _terms(result.text)) / len(query_terms)
        semantic_weight = 1.0 - lexical_weight
        return (semantic_weight * result.score + lexical_weight * overlap, result.score)

    return sorted(candidates, key=ranking_key, reverse=True)[:limit]


def search(
    query: str,
    *,
    embedder: LocalEmbedder,
    store: QdrantVectorStore,
    limit: int = 5,
    document_name: str | None = None,
    document_names: list[str] | None = None,
    lexical_weight: float = 0.5,
) -> list[SearchResult]:
    results, _ = search_with_timings(
        query,
        embedder=embedder,
        store=store,
        limit=limit,
        document_name=document_name,
        document_names=document_names,
        lexical_weight=lexical_weight,
    )
    return results


def search_with_timings(
    query: str,
    *,
    embedder: LocalEmbedder,
    store: QdrantVectorStore,
    limit: int = 5,
    document_name: str | None = None,
    document_names: list[str] | None = None,
    lexical_weight: float = 0.5,
) -> tuple[list[SearchResult], SearchTimings]:
    """Run hybrid search and return stage-level latency measurements."""
    if not query.strip():
        raise ValueError("Query must not be empty")
    if limit < 1:
        raise ValueError("limit must be positive")
    total_start = time.perf_counter()
    embedding_start = time.perf_counter()
    query_vector = embedder.embed_query(query)
    embedding_ms = (time.perf_counter() - embedding_start) * 1000
    # Retrieve a wider pool before reranking so a semantically relevant but
    # lexically distinctive chunk is not lost from the final context.
    vector_start = time.perf_counter()
    semantic_candidates = store.search(
        query_vector,
        limit=max(limit * 10, limit),
        document_name=document_name,
        **({"document_names": document_names} if document_names else {}),
    )
    vector_ms = (time.perf_counter() - vector_start) * 1000
    keyword_search = getattr(store, "keyword_search", None)
    bm25_start = time.perf_counter()
    keyword_candidates = (
        keyword_search(
            query,
            limit=max(limit * 10, limit),
            document_name=document_name,
            **({"document_names": document_names} if document_names else {}),
        )
        if keyword_search is not None
        else []
    )
    bm25_ms = (time.perf_counter() - bm25_start) * 1000

    # Reciprocal Rank Fusion avoids comparing BM25 and cosine score scales.
    merged: dict[str, tuple[SearchResult, float]] = {}
    for rank, candidate in enumerate(semantic_candidates, start=1):
        merged[candidate.chunk_id] = (candidate, 1 / (60 + rank))
    for rank, candidate in enumerate(keyword_candidates, start=1):
        if candidate.chunk_id in merged:
            existing, score = merged[candidate.chunk_id]
            merged[candidate.chunk_id] = (existing, score + 1 / (60 + rank))
        else:
            # Keyword-only candidates have no cosine score; keep their BM25
            # ordering through RRF without letting the raw score dominate the
            # shared semantic/lexical reranker.
            merged[candidate.chunk_id] = (replace(candidate, score=0.0), 1 / (60 + rank))
    candidates = [candidate for candidate, _ in sorted(merged.values(), key=lambda item: item[1], reverse=True)]
    rerank_start = time.perf_counter()
    results = rerank(query, candidates, limit=limit, lexical_weight=lexical_weight)
    rerank_ms = (time.perf_counter() - rerank_start) * 1000
    timings = SearchTimings(
        embedding_ms=embedding_ms,
        vector_ms=vector_ms,
        bm25_ms=bm25_ms,
        rerank_ms=rerank_ms,
        total_ms=(time.perf_counter() - total_start) * 1000,
    )
    return results, timings


def search_multi_hop(
    query: str,
    *,
    embedder: LocalEmbedder,
    store: QdrantVectorStore,
    limit: int = 10,
    lexical_weight: float = 0.5,
) -> list[SearchResult]:
    """Retrieve a broad pool, reserve evidence slots per document, then rerank.

    This uses one hybrid search, so single-document latency is unaffected and
    multi-hop routing does not multiply Qdrant/BM25 requests.
    """
    # If the query names known methods, resolve those names against the index
    # first. Querying each hinted paper separately prevents one highly similar
    # paper from consuming the entire multi-hop context.
    catalog = getattr(store, "list_documents", list)()
    document_names = [str(item["document"]) for item in catalog if "document" in item]
    requested_papers = resolve_requested_papers(query, document_names)
    if len(requested_papers) >= 2:
        # Reserve enough context for every named paper.  The remaining slots
        # are filled globally, but can never evict the per-paper evidence.
        # Each named paper receives an equal, non-evictable share of the
        # context.  For a three-paper summary with limit=6 this is two chunks
        # per paper, rather than one chunk plus globally dominant leftovers.
        quota = max(1, min(3, limit // len(requested_papers)))
        candidates: list[SearchResult] = []
        reserved: list[SearchResult] = []
        for paper in requested_papers[:6]:
            document_query = (
                f"{paper.key} core method architecture mechanism contribution {query}"
            )
            paper_candidates = search(
                document_query,
                embedder=embedder,
                store=store,
                limit=max(8, quota * 4),
                document_name=paper.document_name,
                lexical_weight=lexical_weight,
            )
            candidates.extend(paper_candidates)
            reserved.extend(
                rerank(document_query, paper_candidates, limit=quota, lexical_weight=lexical_weight)
            )
        reserved_ids = {item.chunk_id for item in reserved}
        remaining = rerank(query, candidates, limit=len(candidates), lexical_weight=lexical_weight)
        return (reserved + [item for item in remaining if item.chunk_id not in reserved_ids])[:limit]

    pool = search(
        query,
        embedder=embedder,
        store=store,
        limit=max(limit * 4, 20),
        lexical_weight=lexical_weight,
    )
    if not pool:
        return []
    by_document: dict[str, list[SearchResult]] = {}
    document_order: list[str] = []
    for result in pool:
        if result.document_name not in by_document:
            by_document[result.document_name] = []
            document_order.append(result.document_name)
        by_document[result.document_name].append(result)
    selected_documents = document_order[: min(4, len(document_order))]
    quota = max(2, limit // max(1, len(selected_documents)))
    selected = []
    for document in selected_documents:
        selected.extend(by_document[document][:quota])
    selected_ids = {result.chunk_id for result in selected}
    selected.extend(result for result in pool if result.chunk_id not in selected_ids)
    return rerank(query, selected, limit=limit, lexical_weight=lexical_weight)
