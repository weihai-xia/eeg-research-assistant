"""FastAPI application for citation-preserving EEG paper question answering."""

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.agent_tools import ResearchTools
from app.agent_workflow import AgentAnswerWorkflow, build_workflow
from app.config import Settings
from app.embeddings import LocalEmbedder
from app.ingestion import index_pdf
from app.logging_config import configure_logging
from app.metadata import load_default_metadata
from app.ollama_provider import OllamaProvider
from app.rag import RAGService
from app.vector_store import QdrantVectorStore

logger = logging.getLogger("eeg_research_assistant.api")


class AskRequest(BaseModel):
    question: Annotated[str, Field(min_length=1, max_length=2_000, description="Question about the indexed EEG papers.")]
    limit: Annotated[int | None, Field(ge=1, le=10, description="Maximum evidence chunks returned.")] = None
    document: Annotated[str | None, Field(min_length=1, max_length=255, description="Optional safe PDF filename filter.")] = None
    retrieval_mode: Literal["auto", "single", "multi_hop", "multi_summary"] = Field(
        default="auto",
        description="Routing strategy: automatic, single-paper, two-paper comparison, or three-paper summary.",
    )


class AgentPlanRequest(BaseModel):
    """Input for the inspectable, evidence-only agent workflow."""

    question: Annotated[str, Field(min_length=1, max_length=2_000, description="Research question.")]
    limit: Annotated[int | None, Field(ge=1, le=10, description="Maximum evidence chunks.")] = None
    document: Annotated[str | None, Field(min_length=1, max_length=255, description="Optional PDF filter.")] = None
    retrieval_mode: Literal["auto", "single", "multi_hop", "multi_summary"] = Field(
        default="auto",
        description="Bounded routing mode.",
    )


class Citation(BaseModel):
    document: str = Field(description="Indexed PDF filename.")
    page: int = Field(description="One-based PDF page number.")
    chunk_id: str = Field(description="Deterministic indexed chunk identifier.")
    score: float = Field(description="Final retrieval score.")


class AskResponse(BaseModel):
    answer: str = Field(description="Grounded answer with Evidence labels when applicable.")
    sources: list[Citation] = Field(description="Backend-owned citations for the answer.")
    insufficient_evidence: bool = Field(description="Whether the retrieved evidence was insufficient.")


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
    configure_logging(settings.log_level)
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
    app.state.metadata_store = load_default_metadata()
    app.state.agent_tools = ResearchTools(
        embedder=app.state.rag_service.embedder,
        store=app.state.rag_service.store,
        lexical_weight=settings.lexical_weight,
        default_limit=settings.retrieval_limit,
        metadata_store=app.state.metadata_store,
    )
    app.state.agent_workflow = build_workflow(
        tools=app.state.agent_tools,
        metadata=app.state.metadata_store,
        comparison_chunks_per_paper=settings.agent_comparison_chunks_per_paper,
        summary_chunks_per_paper=settings.agent_summary_chunks_per_paper,
    )
    app.state.agent_answer_workflow = AgentAnswerWorkflow(
        app.state.agent_workflow,
        app.state.rag_service.provider,
        min_retrieval_score=settings.min_retrieval_score,
    )
    yield


app = FastAPI(
    title="EEG Research Assistant API",
    description=(
        "Citation-preserving RAG service for indexed EEG research papers. "
        "The API combines semantic and lexical retrieval, then uses a local Ollama model "
        "to generate answers grounded in backend-owned citations."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


if Settings().cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(Settings().cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Filename", "X-Request-ID"],
    )


@app.middleware("http")
async def request_logging(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or str(uuid4())
    request.state.request_id = request_id
    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        logger.info(
            "http_request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": status_code,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            },
        )


@app.exception_handler(Exception)
async def unhandled_exception(request: Request, exception: Exception) -> JSONResponse:
    request_id = getattr(request.state, "request_id", "unknown")
    logger.exception(
        "unhandled_exception",
        extra={"request_id": request_id, "error_type": type(exception).__name__},
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "request_id": request_id},
    )


@app.get("/health", tags=["Operations"], summary="Liveness check")
async def health(request: Request) -> dict[str, str]:
    settings: Settings = request.app.state.settings
    return {"status": "ok", "environment": settings.app_env, "model": settings.ollama_model}


@app.get(
    "/ready",
    tags=["Operations"],
    summary="Dependency readiness check",
    responses={503: {"description": "Qdrant collection or Ollama model is unavailable."}},
)
async def ready(request: Request) -> JSONResponse:
    """Check that the vector store and configured Ollama model are reachable."""
    settings: Settings = request.app.state.settings
    service: RAGService = request.app.state.rag_service
    dependencies: dict[str, str] = {}
    try:
        collection_ready = service.store.client.collection_exists(settings.collection_name)
        dependencies["qdrant"] = "ok" if collection_ready else "collection_missing"
    except Exception as exception:  # noqa: BLE001 - readiness must not crash
        dependencies["qdrant"] = "unavailable"
        logger.warning(
            "dependency_check_failed",
            extra={"error_type": type(exception).__name__},
        )
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.get(f"{settings.ollama_url.rstrip('/')}/api/tags")
        response.raise_for_status()
        models = response.json().get("models", [])
        model_ready = any(str(model.get("name")) == settings.ollama_model for model in models)
        dependencies["ollama"] = "ok" if model_ready else "model_missing"
    except Exception as exception:  # noqa: BLE001 - readiness must not crash
        dependencies["ollama"] = "unavailable"
        logger.warning(
            "dependency_check_failed",
            extra={"error_type": type(exception).__name__},
        )
    ready_status = all(value == "ok" for value in dependencies.values())
    return JSONResponse(
        status_code=200 if ready_status else 503,
        content={
            "status": "ready" if ready_status else "not_ready",
            "dependencies": dependencies,
        },
    )


@app.post(
    "/ask",
    response_model=AskResponse,
    tags=["RAG"],
    summary="Ask a grounded EEG paper question",
    responses={503: {"description": "Ollama is unavailable."}},
)
async def ask(payload: AskRequest, request: Request) -> AskResponse:
    """Retrieve evidence and generate an answer with backend-owned citations."""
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


@app.post(
    "/agent/plan",
    tags=["Agent"],
    summary="Inspect the bounded agent retrieval plan",
    responses={400: {"description": "Question is invalid."}},
)
async def agent_plan(payload: AgentPlanRequest, request: Request) -> dict[str, object]:
    """Route a question and collect evidence without generating an LLM answer."""
    workflow = request.app.state.agent_workflow
    return workflow.run(
        payload.question,
        limit=payload.limit,
        document_name=payload.document,
        retrieval_mode=payload.retrieval_mode,
    )


@app.post(
    "/agent/answer",
    tags=["Agent"],
    summary="Generate a grounded answer through the bounded agent workflow",
    responses={503: {"description": "Ollama is unavailable."}},
)
async def agent_answer(payload: AgentPlanRequest, request: Request) -> dict[str, object]:
    """Run the bounded workflow and one citation-validated LLM generation step."""
    workflow = request.app.state.agent_answer_workflow
    try:
        return workflow.answer(
            payload.question,
            limit=payload.limit,
            document_name=payload.document,
            retrieval_mode=payload.retrieval_mode,
        )
    except httpx.HTTPError as error:
        raise HTTPException(status_code=503, detail="Ollama is unavailable") from error


@app.post(
    "/documents/ingest",
    response_model=IngestResponse,
    tags=["Documents"],
    summary="Upload and incrementally index a PDF",
    responses={400: {"description": "Invalid filename or empty body."}, 413: {"description": "PDF exceeds 50 MB."}, 422: {"description": "PDF could not be indexed."}},
)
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


@app.get(
    "/documents",
    response_model=list[DocumentInfo],
    tags=["Documents"],
    summary="List indexed documents",
)
def list_documents(request: Request) -> list[DocumentInfo]:
    """List papers currently represented in the vector collection."""
    store: QdrantVectorStore = request.app.state.rag_service.store
    return [DocumentInfo(**item) for item in store.list_documents()]


@app.delete(
    "/documents/{document_name}",
    response_model=DeleteDocumentResponse,
    tags=["Documents"],
    summary="Delete one indexed PDF",
    responses={400: {"description": "Document name is not a safe PDF filename."}, 404: {"description": "Document is not indexed."}},
)
def delete_document(document_name: str, request: Request) -> DeleteDocumentResponse:
    """Delete all indexed chunks for one safe document filename."""
    if Path(document_name).name != document_name or not document_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="document_name must be a safe PDF filename")
    store: QdrantVectorStore = request.app.state.rag_service.store
    deleted_chunks = store.delete_document(document_name)
    if deleted_chunks == 0:
        raise HTTPException(status_code=404, detail="Document is not indexed")
    return DeleteDocumentResponse(document=document_name, deleted_chunks=deleted_chunks)
