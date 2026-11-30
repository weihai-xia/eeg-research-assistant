"""Local stdio entry point for the read-only EEG research MCP server."""

import sys
from contextlib import redirect_stdout
from functools import lru_cache
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from app.agent_tools import ResearchTools
from app.config import Settings
from app.embeddings import LocalEmbedder
from app.metadata import load_default_metadata
from app.vector_store import QdrantVectorStore

mcp = MCPServer("EEG Research Assistant")


@lru_cache(maxsize=1)
def get_research_tools() -> ResearchTools:
    """Create the same read-only retrieval dependencies used by the API."""
    settings = Settings()
    return ResearchTools(
        embedder=LocalEmbedder(settings.embedding_model),
        store=QdrantVectorStore(
            url=settings.qdrant_url,
            collection_name=settings.collection_name,
        ),
        lexical_weight=settings.lexical_weight,
        default_limit=settings.retrieval_limit,
        metadata_store=load_default_metadata(),
    )


def _query(value: str, label: str) -> str:
    if not isinstance(value, str):
        raise ToolError(f"{label} must be text")
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 500:
        raise ToolError(f"{label} must contain 1 to 500 characters")
    return cleaned


def _limit(value: int | None, default: int, maximum: int) -> int:
    if value is None:
        return min(max(default, 1), maximum)
    if type(value) is not int or not 1 <= value <= maximum:
        raise ToolError(f"limit must be between 1 and {maximum}")
    return value


def _document_name(value: str) -> str:
    if not isinstance(value, str):
        raise ToolError("document must be an indexed PDF filename")
    cleaned = value.strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or cleaned in {".", ".."}:
        raise ToolError("document must be an indexed PDF filename")
    return cleaned


def _indexed_document(value: str, tools: ResearchTools) -> str:
    requested = _document_name(value)
    names = {
        str(item["document"]).casefold(): str(item["document"])
        for item in tools.store.list_documents()
        if "document" in item
    }
    try:
        return names[requested.casefold()]
    except KeyError:
        raise ToolError(f"document is not indexed: {requested}") from None


@mcp.tool()
def get_paper_metadata(document: str) -> dict[str, Any] | None:
    """Return catalog metadata for one exact indexed PDF filename."""
    tools = get_research_tools()
    name = _indexed_document(document, tools)
    return tools.get_paper_metadata(name)


@mcp.tool()
def search_papers(
    query: str, limit: int | None = None, document_name: str | None = None
) -> list[dict[str, Any]]:
    """Search indexed EEG papers and return citations without chunk text."""
    text = _query(query, "query")
    tools = get_research_tools()
    count = _limit(limit, tools.default_limit, 10)
    name = _indexed_document(document_name, tools) if document_name is not None else None
    return tools.search_papers(text, limit=count, document_name=name)


@mcp.tool()
def retrieve_evidence(
    query: str, limit: int | None = None, document_name: str | None = None
) -> dict[str, Any]:
    """Retrieve cited EEG paper passages with page, chunk ID, scores, and timings."""
    text = _query(query, "query")
    tools = get_research_tools()
    count = _limit(limit, tools.default_limit, 10)
    name = _indexed_document(document_name, tools) if document_name is not None else None
    return tools.retrieve_evidence(text, limit=count, document_name=name)


@mcp.tool()
def compare_papers(
    question: str, paper_names: list[str], limit_per_paper: int = 3
) -> dict[str, Any]:
    """Retrieve a bounded evidence set for each specified indexed paper."""
    text = _query(question, "question")
    if not isinstance(paper_names, list) or not 2 <= len(paper_names) <= 3:
        raise ToolError("paper_names must contain 2 or 3 filenames")
    names = [_document_name(name) for name in paper_names]
    if len({name.casefold() for name in names}) != len(names):
        raise ToolError("paper_names must be distinct")
    count = _limit(limit_per_paper, 3, 3)
    tools = get_research_tools()
    return tools.compare_papers(text, names, limit_per_paper=count)


def main() -> None:
    """Initialize dependencies and serve the local MCP stdio transport."""
    with redirect_stdout(sys.stderr):
        get_research_tools()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
