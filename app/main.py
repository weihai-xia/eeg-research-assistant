"""FastAPI application for citation-preserving EEG paper question answering."""

from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from app.config import Settings
from app.embeddings import LocalEmbedder
from app.ingestion import index_pdf
from app.ollama_provider import OllamaProvider
from app.rag import RAGService
from app.vector_store import QdrantVectorStore


class AskRequest(BaseModel):
    question: Annotated[str, Field(min_length=1, max_length=2_000)]
    limit: Annotated[int | None, Field(ge=1, le=10)] = None
    document: Annotated[str | None, Field(min_length=1, max_length=255)] = None
    retrieval_mode: Literal["auto", "single", "multi_hop", "multi_summary"] = "auto"


class Citation(BaseModel):
    document: str
    page: int
    chunk_id: str
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[Citation]
    insufficient_evidence: bool


class IngestResponse(BaseModel):
    document: str
    pages: int
    chunks: int


class DocumentInfo(BaseModel):
    document: str
    pages: int
    chunks: int


class DeleteDocumentResponse(BaseModel):
    document: str
    deleted_chunks: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    app.state.settings = settings
    app.state.rag_service = RAGService(
        embedder=LocalEmbedder(settings.embedding_model),
        store=QdrantVectorStore(url=settings.qdrant_url, collection_name=settings.collection_name),
        provider=OllamaProvider(
            base_url=settings.ollama_url,
            model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
        ),
        min_retrieval_score=settings.min_retrieval_score,
        lexical_weight=settings.lexical_weight,
    )
    yield


app = FastAPI(title="EEG Research Assistant", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    settings: Settings = request.app.state.settings
    return {"status": "ok", "model": settings.ollama_model}


@app.post("/ask", response_model=AskResponse)
async def ask(payload: AskRequest, request: Request) -> AskResponse:
    settings: Settings = request.app.state.settings
    service: RAGService = request.app.state.rag_service
    try:
        ask_kwargs = {
            "limit": payload.limit or settings.retrieval_limit,
            "document_name": payload.document,
        }
        if payload.retrieval_mode != "auto":
            ask_kwargs["retrieval_mode"] = payload.retrieval_mode
        result = service.ask(payload.question, **ask_kwargs)
    except httpx.HTTPError as error:
        raise HTTPException(status_code=503, detail="Ollama is unavailable") from error

    return AskResponse(
        answer=result.answer,
        sources=[
            Citation(
                document=source.document_name,
                page=source.page_number,
                chunk_id=source.chunk_id,
                score=source.score,
            )
            for source in result.sources
        ],
        insufficient_evidence=result.insufficient_evidence,
    )


@app.post("/documents/ingest", response_model=IngestResponse)
async def ingest_document(request: Request) -> IngestResponse:
    """Index a PDF sent as an ``application/pdf`` request body."""
    filename = request.query_params.get("filename") or request.headers.get("x-filename")
    if not filename or Path(filename).name != filename or not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Provide a safe PDF filename using ?filename=paper.pdf or X-Filename.",
        )
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="The PDF request body is empty.")
    if len(body) > 50 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="PDF exceeds the 50 MB upload limit.")

    settings: Settings = request.app.state.settings
    embedder: LocalEmbedder = request.app.state.rag_service.embedder
    store: QdrantVectorStore = request.app.state.rag_service.store
    with NamedTemporaryFile(suffix=".pdf") as temporary:
        temporary.write(body)
        temporary.flush()
        try:
            page_count, chunk_count = index_pdf(
                Path(temporary.name),
                embedder=embedder,
                store=store,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                document_name=filename,
                source_path=filename,
            )
        except (ValueError, RuntimeError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    return IngestResponse(document=filename, pages=page_count, chunks=chunk_count)


@app.get("/documents", response_model=list[DocumentInfo])
def list_documents(request: Request) -> list[DocumentInfo]:
    """List papers currently represented in the vector collection."""
    store: QdrantVectorStore = request.app.state.rag_service.store
    return [DocumentInfo(**item) for item in store.list_documents()]


@app.delete("/documents/{document_name}", response_model=DeleteDocumentResponse)
def delete_document(document_name: str, request: Request) -> DeleteDocumentResponse:
    """Delete all indexed chunks for one safe document filename."""
    if Path(document_name).name != document_name or not document_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="document_name must be a safe PDF filename")
    store: QdrantVectorStore = request.app.state.rag_service.store
    deleted_chunks = store.delete_document(document_name)
    if deleted_chunks == 0:
        raise HTTPException(status_code=404, detail="Document is not indexed")
    return DeleteDocumentResponse(document=document_name, deleted_chunks=deleted_chunks)
