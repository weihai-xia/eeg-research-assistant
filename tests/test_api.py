import asyncio
import json

import httpx
import pytest
from starlette.requests import Request

from app.main import app, ready
from app.models import RAGAnswer, SearchResult


class FakeSettings:
    app_env = "test"
    ollama_model = "qwen3:4b-instruct"
    ollama_url = "http://ollama.test"
    collection_name = "eeg_papers"
    retrieval_limit = 5


def result(*, score: float = 0.8) -> SearchResult:
    return SearchResult(
        chunk_id="chunk-001",
        document_name="paper.pdf",
        page_number=3,
        score=score,
        text="The method aligns EEG domains.",
    )


class FakeRAGService:
    def __init__(self, answer: RAGAnswer | None = None, error: Exception | None = None) -> None:
        self.answer_result = answer
        self.error = error
        self.calls: list[tuple[str, int, str | None]] = []
        self.store = None

    def ask(self, question: str, *, limit: int, document_name: str | None = None) -> RAGAnswer:
        self.calls.append((question, limit, document_name))
        if self.error:
            raise self.error
        assert self.answer_result is not None
        return self.answer_result


def client_for(service: FakeRAGService) -> None:
    # ASGITransport does not run the production lifespan, so the expensive real
    # embedding model is never loaded in API unit tests.
    app.state.settings = FakeSettings()
    app.state.rag_service = service


def post(service: FakeRAGService, path: str, **kwargs: object) -> httpx.Response:
    client_for(service)

    async def send() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(path, **kwargs)

    return asyncio.run(send())


def get(service: FakeRAGService, path: str, **kwargs: object) -> httpx.Response:
    client_for(service)

    async def send() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get(path, **kwargs)

    return asyncio.run(send())


def call_ready(service: FakeRAGService) -> httpx.Response:
    client_for(service)
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/ready",
            "headers": [],
            "query_string": b"",
            "scheme": "http",
            "server": ("test", 80),
            "client": ("test", 1234),
            "app": app,
        }
    )
    return asyncio.run(ready(request))


def response_json(response: object) -> dict[str, object]:
    assert hasattr(response, "body")
    return json.loads(response.body)


def test_ask_returns_answer_and_backend_sources() -> None:
    service = FakeRAGService(
        answer=RAGAnswer(
            answer="The method aligns EEG domains [Evidence 1].",
            sources=[result()],
            insufficient_evidence=False,
        )
    )

    response = post(service, "/ask", json={"question": "How are EEG domains aligned?", "limit": 3})

    assert response.status_code == 200
    assert response.headers["x-request-id"]
    assert response.json() == {
        "answer": "The method aligns EEG domains [Evidence 1].",
        "sources": [
            {
                "document": "paper.pdf",
                "page": 3,
                "chunk_id": "chunk-001",
                "score": 0.8,
            }
        ],
        "insufficient_evidence": False,
    }
    assert service.calls == [("How are EEG domains aligned?", 3, None)]


def test_ask_passes_document_filter_to_rag_service() -> None:
    service = FakeRAGService(
        answer=RAGAnswer(
            answer="The method aligns EEG domains [Evidence 1].",
            sources=[result()],
            insufficient_evidence=False,
        )
    )

    response = post(
        service,
        "/ask",
        json={"question": "How are EEG domains aligned?", "document": "paper.pdf"},
    )

    assert response.status_code == 200
    assert service.calls == [("How are EEG domains aligned?", 5, "paper.pdf")]


def test_ask_rejects_empty_question() -> None:
    response = post(FakeRAGService(), "/ask", json={"question": ""})

    assert response.status_code == 422


def test_ask_returns_503_when_ollama_is_unavailable() -> None:
    request = httpx.Request("POST", "http://localhost:11434/api/chat")
    service = FakeRAGService(error=httpx.ConnectError("connection refused", request=request))

    response = post(service, "/ask", json={"question": "Any answer?"})

    assert response.status_code == 503
    assert response.json()["detail"] == "Ollama is unavailable"


def test_ask_preserves_insufficient_evidence_flag() -> None:
    service = FakeRAGService(
        answer=RAGAnswer(
            answer="The retrieved evidence is insufficient.",
            sources=[result(score=0.2)],
            insufficient_evidence=True,
        )
    )

    response = post(service, "/ask", json={"question": "Unsupported question"})

    assert response.status_code == 200
    assert response.json()["insufficient_evidence"] is True


def test_health_reports_liveness() -> None:
    response = get(FakeRAGService(), "/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "environment": "test",
        "model": "qwen3:4b-instruct",
    }


def test_openapi_describes_public_api() -> None:
    response = get(FakeRAGService(), "/openapi.json")

    assert response.status_code == 200
    schema = response.json()
    assert schema["info"]["title"] == "EEG Research Assistant API"
    assert schema["info"]["version"] == "0.1.0"
    assert set(schema["paths"]) >= {
        "/health",
        "/ready",
        "/ask",
        "/documents",
        "/documents/ingest",
        "/documents/{document_name}",
    }


class FakeQdrantClient:
    def __init__(self, collection_exists: bool) -> None:
        self.collection_exists_value = collection_exists

    def collection_exists(self, collection_name: str) -> bool:
        assert collection_name == "eeg_papers"
        return self.collection_exists_value


def test_ready_reports_missing_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    service = FakeRAGService()
    service.store = type("Store", (), {"client": FakeQdrantClient(False)})()

    class MissingModelResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, list[object]]:
            return {"models": []}

    class MissingModelClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def get(self, url: str) -> MissingModelResponse:
            assert url.endswith("/api/tags")
            return MissingModelResponse()

    monkeypatch.setattr("app.main.httpx.AsyncClient", lambda **kwargs: MissingModelClient())
    response = call_ready(service)

    assert response.status_code == 503
    assert response_json(response) == {
        "status": "not_ready",
        "dependencies": {"qdrant": "collection_missing", "ollama": "model_missing"},
    }


def test_ready_reports_all_dependencies_healthy(monkeypatch: pytest.MonkeyPatch) -> None:
    service = FakeRAGService()
    service.store = type("Store", (), {"client": FakeQdrantClient(True)})()

    class HealthyModelResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, list[dict[str, str]]]:
            return {"models": [{"name": "qwen3:4b-instruct"}]}

    class HealthyModelClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def get(self, url: str) -> HealthyModelResponse:
            assert url.endswith("/api/tags")
            return HealthyModelResponse()

    monkeypatch.setattr("app.main.httpx.AsyncClient", lambda **kwargs: HealthyModelClient())
    response = call_ready(service)

    assert response.status_code == 200
    assert response_json(response) == {
        "status": "ready",
        "dependencies": {"qdrant": "ok", "ollama": "ok"},
    }
