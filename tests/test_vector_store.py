from qdrant_client import QdrantClient

from app.models import Chunk
from app.vector_store import QdrantVectorStore


def test_qdrant_store_returns_chunk_with_citation_metadata() -> None:
    store = QdrantVectorStore(
        client=QdrantClient(":memory:"),
        collection_name="test_eeg_papers",
    )
    chunk = Chunk(
        chunk_id="b4aeb907-58a6-45dd-ae50-7a7ca37d1a7d",
        document_name="HEEGNet.pdf",
        source_path="data/papers/HEEGNet.pdf",
        page_number=5,
        chunk_index=0,
        text="Hyperbolic domain alignment reduces cross-subject distribution shift.",
    )

    store.upsert([chunk], [[1.0, 0.0, 0.0]])
    results = store.search([1.0, 0.0, 0.0], limit=1)

    assert len(results) == 1
    assert results[0].document_name == "HEEGNet.pdf"
    assert results[0].page_number == 5
    assert results[0].text == chunk.text


def test_qdrant_store_can_filter_by_document_name() -> None:
    store = QdrantVectorStore(
        client=QdrantClient(":memory:"),
        collection_name="test_eeg_filter",
    )
    chunks = [
        Chunk(
            chunk_id="00000000-0000-0000-0000-000000000001",
            document_name="paper-a.pdf",
            source_path="paper-a.pdf",
            page_number=1,
            chunk_index=0,
            text="domain alignment",
        ),
        Chunk(
            chunk_id="00000000-0000-0000-0000-000000000002",
            document_name="paper-b.pdf",
            source_path="paper-b.pdf",
            page_number=1,
            chunk_index=0,
            text="domain alignment",
        ),
    ]

    store.upsert(chunks, [[1.0, 0.0], [0.9, 0.1]])
    results = store.search([1.0, 0.0], limit=5, document_name="paper-b.pdf")

    assert len(results) == 1
    assert results[0].document_name == "paper-b.pdf"


def test_qdrant_store_keyword_search_matches_exact_terms() -> None:
    store = QdrantVectorStore(
        client=QdrantClient(":memory:"),
        collection_name="test_eeg_bm25",
    )
    chunks = [
        Chunk(
            chunk_id="00000000-0000-0000-0000-000000000011",
            document_name="paper.pdf",
            source_path="paper.pdf",
            page_number=1,
            chunk_index=0,
            text="HHSW aligns a hyperbolic Gaussian distribution.",
        ),
        Chunk(
            chunk_id="00000000-0000-0000-0000-000000000012",
            document_name="paper.pdf",
            source_path="paper.pdf",
            page_number=2,
            chunk_index=0,
            text="The model reports balanced accuracy results.",
        ),
    ]
    store.upsert(chunks, [[1.0, 0.0], [0.9, 0.1]])

    results = store.keyword_search("HHSW hyperbolic Gaussian", limit=1)

    assert [result.chunk_id for result in results] == [chunks[0].chunk_id]


def test_qdrant_store_lists_and_deletes_document() -> None:
    store = QdrantVectorStore(
        client=QdrantClient(":memory:"),
        collection_name="test_eeg_documents",
    )
    chunks = [
        Chunk(
            chunk_id="00000000-0000-0000-0000-000000000021",
            document_name="paper-a.pdf",
            source_path="paper-a.pdf",
            page_number=1,
            chunk_index=0,
            text="first",
        ),
        Chunk(
            chunk_id="00000000-0000-0000-0000-000000000022",
            document_name="paper-a.pdf",
            source_path="paper-a.pdf",
            page_number=2,
            chunk_index=0,
            text="second",
        ),
    ]
    store.upsert(chunks, [[1.0, 0.0], [0.9, 0.1]])

    assert store.list_documents() == [{"document": "paper-a.pdf", "chunks": 2, "pages": 2}]
    assert store.delete_document("paper-a.pdf") == 2
    assert store.list_documents() == []
