# Structured Paper Metadata

The repository catalog at `data/papers_catalog.jsonl` is the source of truth for
paper-level metadata. `app/metadata.py` exposes it as typed `PaperMetadata`
records without changing the Qdrant chunk index.

Each record contains:

- identity: indexed PDF filename, title, DOI, OpenAlex ID, and PDF URL;
- publication data: year and optional authors/abstract;
- research facets: category, topics, datasets, tasks, and methods;
- `extra`: fields from future catalog versions that are not yet modeled.

The current downloader catalog has category, title, year, DOI, OpenAlex ID,
PDF URL, and filename. Topics, tasks, and methods are deterministically inferred
from the category and title. If later catalog rows provide `authors`,
`abstract`, `datasets`, `tasks`, or `methods`, those values are merged into the
same typed record.

## Querying metadata

```python
from app.metadata import load_default_metadata

catalog = load_default_metadata()
papers = catalog.search(
    "hyperbolic EEG",
    topic="hyperbolic representation learning",
    limit=10,
)
paper = catalog.get("heegnet.pdf")
```

The Agent tool collection exposes the same layer through:

```python
tools.get_paper_metadata("heegnet.pdf")
tools.search_paper_metadata("cross-subject", task="emotion recognition")
```

Metadata filtering can also constrain `search_papers`, so a router can first
select a topic or task and only then spend retrieval time on matching PDFs.

## Extending the catalog

The downloader can continue to append JSONL rows. Keep `file` stable because it
is the key used by Qdrant payloads and citations. Optional richer fields should
use JSON arrays for `authors`, `datasets`, `tasks`, and `methods`.
