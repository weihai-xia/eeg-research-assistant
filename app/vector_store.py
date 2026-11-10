"""A deliberately small Qdrant adapter for the Milestone 1 retrieval pipeline."""

import math
import re
import unicodedata

from qdrant_client import QdrantClient, models

from app.models import Chunk, SearchResult

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(unicodedata.normalize("NFKC", text).lower())


def _document_filter(
    document_name: str | None = None,
    document_names: list[str] | None = None,
) -> models.Filter | None:
    names = document_names or ([document_name] if document_name else [])
    if not names:
        return None
    condition = (
        models.FieldCondition(
            key="document_name",
            match=models.MatchValue(value=names[0]),
        )
        if len(names) == 1
        else models.FieldCondition(
            key="document_name",
            match=models.MatchAny(any=names),
        )
    )
    return models.Filter(must=[condition])


class QdrantVectorStore:
    def __init__(
        self,
        *,
        url: str | None = None,
        collection_name: str,
        client: QdrantClient | None = None,
    ) -> None:
        if client is None and url is None:
            raise ValueError("Provide either a Qdrant URL or a Qdrant client")
        self.client = client or QdrantClient(url=url)
        self.collection_name = collection_name

    def ensure_collection(self, vector_size: int) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
            )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Every chunk must have exactly one embedding vector")
        if not chunks:
            return

        self.ensure_collection(vector_size=len(vectors[0]))
        points = [
            models.PointStruct(
                id=chunk.chunk_id,
                vector=vector,
                payload={
                    "text": chunk.text,
                    "document_name": chunk.document_name,
                    "source_path": chunk.source_path,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self.client.upsert(collection_name=self.collection_name, points=points, wait=True)

    def search(
        self,
        query_vector: list[float],
        *,
        limit: int,
        document_name: str | None = None,
        document_names: list[str] | None = None,
    ) -> list[SearchResult]:
        query_filter = _document_filter(document_name, document_names)
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            with_payload=True,
            limit=limit,
            query_filter=query_filter,
        )
        return [
            SearchResult(
                chunk_id=str(point.id),
                document_name=str(point.payload["document_name"]),
                page_number=int(point.payload["page_number"]),
                score=float(point.score),
                text=str(point.payload["text"]),
            )
            for point in response.points
        ]

    def keyword_search(
        self,
        query: str,
        *,
        limit: int,
        document_name: str | None = None,
        document_names: list[str] | None = None,
    ) -> list[SearchResult]:
        """Run a small BM25 search over stored text payloads.

        This intentionally keeps the index dependency-free for the MVP. Qdrant
        remains the source of truth; chunks are streamed with ``scroll`` and
        scored locally, which is appropriate for the current research corpus.
        """
        query_terms = _tokens(query)
        if not query_terms:
            return []
        scroll_filter = _document_filter(document_name, document_names)

        points: list[models.Record] = []
        offset = None
        while True:
            batch, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=scroll_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            points.extend(batch)
            if offset is None or not batch:
                break

        documents = [_tokens(str(point.payload.get("text", ""))) for point in points]
        if not documents:
            return []
        avgdl = sum(len(document) for document in documents) / len(documents) or 1.0
        document_frequency = {
            term: sum(term in document for document in documents) for term in set(query_terms)
        }
        scored: list[tuple[float, models.Record]] = []
        for point, document in zip(points, documents, strict=True):
            length = len(document) or 1
            counts = {term: document.count(term) for term in set(query_terms)}
            score = 0.0
            for term, frequency in counts.items():
                if frequency == 0:
                    continue
                idf = math.log(1 + (len(documents) - document_frequency[term] + 0.5) /
                               (document_frequency[term] + 0.5))
                score += idf * (frequency * 2.2) / (
                    frequency + 1.2 * (0.25 + 0.75 * length / avgdl)
                )
            if score > 0:
                scored.append((score, point))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            SearchResult(
                chunk_id=str(point.id),
                document_name=str(point.payload["document_name"]),
                page_number=int(point.payload["page_number"]),
                # Keep the score on a roughly [0, 1) scale so the shared
                # reranker does not let raw BM25 values dominate cosine scores.
                score=float(score / (score + 1)),
                text=str(point.payload["text"]),
            )
            for score, point in scored[:limit]
        ]

    def list_documents(self) -> list[dict[str, int | str]]:
        """Return indexed document names with chunk and page counts."""
        points: list[models.Record] = []
        offset = None
        while True:
            batch, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=["document_name", "page_number"],
                with_vectors=False,
            )
            points.extend(batch)
            if offset is None or not batch:
                break

        grouped: dict[str, dict[str, object]] = {}
        for point in points:
            name = str(point.payload["document_name"])
            item = grouped.setdefault(name, {"document": name, "chunks": 0, "pages": set()})
            item["chunks"] = int(item["chunks"]) + 1
            pages = item["pages"]
            assert isinstance(pages, set)
            pages.add(int(point.payload["page_number"]))
        return [
            {
                "document": name,
                "chunks": int(item["chunks"]),
                "pages": len(item["pages"]),
            }
            for name, item in sorted(grouped.items())
        ]

    def delete_document(self, document_name: str) -> int:
        """Delete all chunks belonging to one document and return their count."""
        existing = next(
            (item for item in self.list_documents() if item["document"] == document_name),
            None,
        )
        if existing is None:
            return 0
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_name",
                            match=models.MatchValue(value=document_name),
                        )
                    ]
                )
            ),
            wait=True,
        )
        return int(existing["chunks"])
