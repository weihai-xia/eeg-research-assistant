"""Extract PDF pages and split them into citation-preserving text chunks."""

import re
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import NAMESPACE_URL, uuid5

import pymupdf

from app.models import Chunk, PageText

if TYPE_CHECKING:
    from app.embeddings import LocalEmbedder
    from app.vector_store import QdrantVectorStore


def extract_pdf_pages(
    pdf_path: Path,
    *,
    document_name: str | None = None,
    source_path: str | None = None,
) -> list[PageText]:
    """Return non-empty PDF pages while retaining one-based source page numbers."""
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, received: {pdf_path}")
    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)

    pages: list[PageText] = []
    logical_document_name = document_name or pdf_path.name
    logical_source_path = source_path or str(pdf_path)
    with pymupdf.open(pdf_path) as pdf:
        for page_index, page in enumerate(pdf):
            text = normalise_text(page.get_text("text"))
            if text:
                pages.append(
                    PageText(
                        document_name=logical_document_name,
                        source_path=logical_source_path,
                        page_number=page_index + 1,
                        text=text,
                    )
                )
    return pages


def normalise_text(text: str) -> str:
    """Remove extraction noise while preserving paragraph boundaries."""
    paragraphs = (re.sub(r"[ \t]+", " ", paragraph).strip() for paragraph in text.splitlines())
    return "\n".join(paragraph for paragraph in paragraphs if paragraph)


def split_text(text: str, *, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split on natural whitespace near the limit and overlap adjacent chunks."""
    if chunk_size < 1 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    text_length = len(text)
    while start < text_length:
        end = min(start + chunk_size, text_length)
        if end < text_length:
            boundary = max(text.rfind("\n", start, end), text.rfind(" ", start, end))
            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == text_length:
            break
        start = max(end - chunk_overlap, start + 1)
    return chunks


def chunk_pages(pages: list[PageText], *, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Create chunks whose IDs and metadata let every result cite its PDF page."""
    chunks: list[Chunk] = []
    for page in pages:
        for chunk_index, text in enumerate(
            split_text(page.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        ):
            stable_key = f"{page.source_path}:{page.page_number}:{chunk_index}"
            chunks.append(
                Chunk(
                    chunk_id=str(uuid5(NAMESPACE_URL, stable_key)),
                    document_name=page.document_name,
                    source_path=page.source_path,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    text=text,
                )
            )
    return chunks


def index_pdf(
    pdf_path: Path,
    *,
    embedder: "LocalEmbedder",
    store: "QdrantVectorStore",
    chunk_size: int,
    chunk_overlap: int,
    document_name: str | None = None,
    source_path: str | None = None,
    show_progress_bar: bool = True,
) -> tuple[int, int]:
    """Extract, embed, and upsert one PDF; return ``(pages, chunks)`` indexed."""
    pages = extract_pdf_pages(pdf_path, document_name=document_name, source_path=source_path)
    chunks = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        raise ValueError("No extractable text was found in this PDF")
    vectors = embedder.embed_documents(
        [chunk.text for chunk in chunks], show_progress_bar=show_progress_bar
    )
    store.upsert(chunks, vectors)
    return len(pages), len(chunks)
