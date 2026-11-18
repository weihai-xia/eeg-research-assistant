"""Structured metadata for indexed EEG papers.

The downloader catalog is intentionally small and stable. This module turns
its records into a typed metadata view, adding deterministic topic, task, and
method tags inferred from the catalog category and title. Optional richer
fields (authors, abstract, datasets, methods) are accepted when a future
catalog provides them, without changing the retrieval index.
"""

import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_CATEGORY_TAGS: dict[str, tuple[str, ...]] = {
    "cross_domain_adaptation": ("EEG", "domain adaptation", "cross-subject"),
    "source_free_adaptation": ("EEG", "source-free adaptation", "test-time adaptation"),
    "riemannian_geometry": ("EEG", "Riemannian geometry"),
    "hyperbolic_representation": ("EEG", "hyperbolic representation learning"),
    "domain_normalization": ("EEG", "domain normalization"),
    "motor_imagery_ssvep": ("EEG", "BCI", "motor imagery", "SSVEP"),
    "emotion_intracranial": ("EEG", "emotion recognition", "intracranial EEG"),
}


@dataclass(frozen=True)
class PaperMetadata:
    """Stable metadata record keyed by the indexed PDF filename."""

    document: str
    title: str
    year: int | None = None
    category: str = ""
    doi: str | None = None
    openalex_id: str | None = None
    pdf_url: str | None = None
    authors: tuple[str, ...] = ()
    abstract: str | None = None
    topics: tuple[str, ...] = ()
    datasets: tuple[str, ...] = ()
    tasks: tuple[str, ...] = ()
    methods: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation for APIs and agents."""
        data = asdict(self)
        for key in ("authors", "topics", "datasets", "tasks", "methods"):
            data[key] = list(data[key])
        return data


def _as_tuple(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,) if value.strip() else ()
    if isinstance(value, Iterable):
        return tuple(str(item).strip() for item in value if str(item).strip())
    return ()


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value for value in values if value))


def _inferred_tags(row: dict[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    category = str(row.get("category", "")).lower()
    title = str(row.get("title", ""))
    text = f"{category} {title}".lower()
    topics = list(_CATEGORY_TAGS.get(category, ("EEG",)))
    tasks: list[str] = []
    methods: list[str] = []
    datasets: list[str] = []
    patterns = (
        ("emotion recognition", "emotion recognition", tasks),
        ("emotion", "emotion recognition", tasks),
        ("motor imagery", "motor imagery", tasks),
        ("ssvep", "SSVEP", tasks),
        ("seizure", "seizure prediction", tasks),
        ("sleep", "sleep staging", tasks),
        ("brain-computer interface", "BCI", tasks),
        ("bci", "BCI", tasks),
        ("attention", "attention", methods),
        ("transformer", "Transformer", methods),
        ("conformer", "Conformer", methods),
        ("hyperbolic", "hyperbolic representation", methods),
        ("domain adaptation", "domain adaptation", methods),
        ("normalization", "domain normalization", methods),
        ("riemannian", "Riemannian geometry", methods),
        ("contrastive", "contrastive learning", methods),
        ("graph neural", "graph neural network", methods),
    )
    for needle, tag, target in patterns:
        if needle in text:
            target.append(tag)
    for dataset in ("DEAP", "SEED", "SEED-IV", "DREAMER", "PhysioNet", "BCI Competition"):
        if dataset.lower() in text:
            datasets.append(dataset)
    return _unique(topics), _unique(datasets), _unique(tasks), _unique(methods)


def metadata_from_row(row: dict[str, Any]) -> PaperMetadata:
    """Create one typed record from a downloader catalog row."""
    topics, inferred_datasets, inferred_tasks, inferred_methods = _inferred_tags(row)
    known = {"category", "title", "doi", "openalex_id", "year", "pdf_url", "file"}
    return PaperMetadata(
        document=str(row.get("file", "")),
        title=str(row.get("title", row.get("file", ""))),
        year=int(row["year"]) if row.get("year") is not None else None,
        category=str(row.get("category", "")),
        doi=str(row["doi"]) if row.get("doi") else None,
        openalex_id=str(row["openalex_id"]) if row.get("openalex_id") else None,
        pdf_url=str(row["pdf_url"]) if row.get("pdf_url") else None,
        authors=_as_tuple(row.get("authors")),
        abstract=str(row["abstract"]) if row.get("abstract") else None,
        topics=_unique((*topics, *_as_tuple(row.get("topics")))),
        datasets=_unique((*inferred_datasets, *_as_tuple(row.get("datasets")))),
        tasks=_unique((*inferred_tasks, *_as_tuple(row.get("tasks")))),
        methods=_unique((*inferred_methods, *_as_tuple(row.get("methods")))),
        extra={key: value for key, value in row.items() if key not in known},
    )


class PaperMetadataStore:
    """Load and query metadata without requiring a database migration."""

    def __init__(self, records: Iterable[PaperMetadata] = ()) -> None:
        self._records = {record.document: record for record in records if record.document}

    @classmethod
    def from_jsonl(cls, path: Path) -> "PaperMetadataStore":
        records: list[PaperMetadata] = []
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    records.append(metadata_from_row(json.loads(line)))
                except (TypeError, ValueError, json.JSONDecodeError) as error:
                    raise ValueError(f"Invalid metadata row at {path}:{line_number}") from error
        return cls(records)

    def get(self, document: str) -> PaperMetadata | None:
        """Return metadata by exact filename, case-insensitively."""
        lowered = document.lower()
        return next((record for name, record in self._records.items() if name.lower() == lowered), None)

    def all(self) -> list[PaperMetadata]:
        return sorted(self._records.values(), key=lambda record: record.title.lower())

    def search(
        self,
        query: str = "",
        *,
        category: str | None = None,
        year: int | None = None,
        topic: str | None = None,
        task: str | None = None,
        method: str | None = None,
        limit: int = 20,
    ) -> list[PaperMetadata]:
        """Filter metadata using exact facets and simple title/tag matching."""
        if limit < 1:
            raise ValueError("limit must be positive")
        query_terms = {term for term in re.findall(r"[a-z0-9]+", query.lower()) if len(term) > 2}
        candidates: list[tuple[int, PaperMetadata]] = []
        for record in self._records.values():
            if category and record.category.lower() != category.lower():
                continue
            if year is not None and record.year != year:
                continue
            if topic and topic.lower() not in {item.lower() for item in record.topics}:
                continue
            if task and task.lower() not in {item.lower() for item in record.tasks}:
                continue
            if method and method.lower() not in {item.lower() for item in record.methods}:
                continue
            searchable = " ".join(
                (record.title, record.category, *record.topics, *record.tasks, *record.methods)
            ).lower()
            score = sum(term in searchable for term in query_terms)
            if query_terms and score == 0:
                continue
            candidates.append((score, record))
        candidates.sort(key=lambda item: (-item[0], item[1].title.lower()))
        return [record for _, record in candidates[:limit]]


def load_default_metadata() -> PaperMetadataStore:
    """Load the repository catalog for API and agent integrations."""
    catalog = Path(__file__).resolve().parents[1] / "data" / "papers_catalog.jsonl"
    return PaperMetadataStore.from_jsonl(catalog)
