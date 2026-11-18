import json
from pathlib import Path

import pytest

from app.agent_tools import ResearchTools
from app.metadata import PaperMetadataStore, load_default_metadata, metadata_from_row


def test_metadata_from_catalog_row_infers_structured_tags() -> None:
    record = metadata_from_row(
        {
            "category": "hyperbolic_representation",
            "title": "Hyperbolic EEG Transformer for Emotion Recognition",
            "year": 2026,
            "file": "paper.pdf",
        }
    )

    assert record.document == "paper.pdf"
    assert "hyperbolic representation learning" in record.topics
    assert "emotion recognition" in record.tasks
    assert "Transformer" in record.methods
    json.dumps(record.to_dict())


def test_metadata_store_filters_and_matches_query(tmp_path: Path) -> None:
    path = tmp_path / "catalog.jsonl"
    path.write_text(
        json.dumps(
            {
                "category": "source_free_adaptation",
                "title": "Test-Time Adaptation for EEG",
                "year": 2026,
                "file": "tta.pdf",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    store = PaperMetadataStore.from_jsonl(path)

    result = store.search("test time", task="BCI")

    assert result == []
    assert store.search("test time")[0].document == "tta.pdf"


def test_default_metadata_has_unique_catalog_documents() -> None:
    records = load_default_metadata().all()

    assert len(records) == 100
    assert len({record.document for record in records}) == len(records)


def test_agent_tools_can_query_metadata() -> None:
    metadata = PaperMetadataStore(
        [metadata_from_row({"title": "EEG Attention", "file": "attention.pdf"})]
    )
    tools = ResearchTools(object(), object(), metadata_store=metadata)  # type: ignore[arg-type]

    assert tools.get_paper_metadata("ATTENTION.PDF")["document"] == "attention.pdf"
    assert tools.search_paper_metadata("attention")[0]["document"] == "attention.pdf"


def test_metadata_store_rejects_non_positive_limit() -> None:
    with pytest.raises(ValueError, match="limit must be positive"):
        PaperMetadataStore().search(limit=0)
