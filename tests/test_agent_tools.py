import json

import pytest

from app.agent_tools import ResearchTools
from app.models import SearchResult


class FakeEmbedder:
    def embed_query(self, query: str) -> list[float]:
        assert query
        return [1.0, 0.0]


class FakeStore:
    def __init__(self) -> None:
        self.documents = [
            {"document": "heegnet.pdf", "pages": 4, "chunks": 2},
            {"document": "latte.pdf", "pages": 5, "chunks": 2},
        ]

    def list_documents(self) -> list[dict[str, int | str]]:
        return self.documents

    def search(self, query_vector: list[float], *, limit: int, document_name: str | None = None, document_names: list[str] | None = None) -> list[SearchResult]:
        assert query_vector == [1.0, 0.0]
        names = document_names or ([document_name] if document_name else None)
        candidates = [
            SearchResult("heeg-1", "heegnet.pdf", 2, 0.8, "HEEGNet aligns EEG domains."),
            SearchResult("latte-1", "latte.pdf", 3, 0.7, "LATTE uses hyperbolic attention."),
        ]
        if names:
            candidates = [item for item in candidates if item.document_name in names]
        return candidates[:limit]


def test_retrieve_evidence_is_json_serializable() -> None:
    tools = ResearchTools(FakeEmbedder(), FakeStore(), default_limit=2)

    result = tools.retrieve_evidence("domain alignment")

    assert result["limit"] == 2
    assert result["evidence"][0]["document"] == "heegnet.pdf"
    assert "total_ms" in result["timings"]
    json.dumps(result)


def test_search_papers_returns_compact_citations_without_text() -> None:
    tools = ResearchTools(FakeEmbedder(), FakeStore())

    result = tools.search_papers("hyperbolic attention", limit=1)

    assert len(result) == 1
    assert result[0]["chunk_id"] in {"heeg-1", "latte-1"}
    assert "text" not in result[0]


def test_compare_papers_reserves_evidence_per_requested_document() -> None:
    tools = ResearchTools(FakeEmbedder(), FakeStore())

    result = tools.compare_papers("Compare domain alignment", ["HEEGNET.PDF", "latte.pdf"])

    assert result["missing_documents"] == []
    assert [paper["document"] for paper in result["papers"]] == ["heegnet.pdf", "latte.pdf"]
    assert all(paper["evidence"] for paper in result["papers"])


def test_compare_papers_reports_missing_documents() -> None:
    tools = ResearchTools(FakeEmbedder(), FakeStore())

    result = tools.compare_papers("Compare methods", ["heegnet.pdf", "missing.pdf"])

    assert result["missing_documents"] == ["missing.pdf"]
    assert len(result["papers"]) == 1


@pytest.mark.parametrize("paper_names", [[], ["heegnet.pdf"]])
def test_compare_papers_requires_two_documents(paper_names: list[str]) -> None:
    tools = ResearchTools(FakeEmbedder(), FakeStore())

    with pytest.raises(ValueError, match="at least two"):
        tools.compare_papers("Compare methods", paper_names)
