"""Local stdio entry point for the read-only EEG research MCP server."""

import sys
from contextlib import redirect_stdout
from functools import lru_cache

from mcp.server import MCPServer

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


def main() -> None:
    """Initialize dependencies and serve the local MCP stdio transport."""
    with redirect_stdout(sys.stderr):
        get_research_tools()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
