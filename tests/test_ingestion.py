from app.ingestion import chunk_pages, normalise_text, split_text
from app.models import PageText


def test_normalise_text_removes_blank_lines_and_extra_spaces() -> None:
    assert normalise_text("  EEG   text\n\n next\tline  ") == "EEG text\nnext line"


def test_split_text_respects_size_and_keeps_overlap() -> None:
    chunks = split_text("alpha beta gamma delta epsilon zeta", chunk_size=18, chunk_overlap=6)

    assert len(chunks) > 1
    assert all(len(chunk) <= 18 for chunk in chunks)
    assert "gamma" in chunks[0]
    assert "gamma" in chunks[1]


def test_chunks_retain_document_and_page_metadata() -> None:
    pages = [
        PageText(
            document_name="HEEGNet.pdf",
            source_path="data/papers/HEEGNet.pdf",
            page_number=5,
            text="A short description of domain adaptation.",
        )
    ]

    chunks = chunk_pages(pages, chunk_size=100, chunk_overlap=10)

    assert len(chunks) == 1
    assert chunks[0].document_name == "HEEGNet.pdf"
    assert chunks[0].page_number == 5
    assert chunks[0].chunk_index == 0
    assert chunks[0].chunk_id
