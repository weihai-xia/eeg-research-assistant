# Local MCP Server v1: Read-only boundary

This document fixes the contract for the first local MCP adapter. The adapter
will expose existing `ResearchTools` methods over stdio. It will not change
retrieval ranking, build an additional agent, or generate an LLM answer.

## Allowed operations

| MCP tool | Backend method | Inputs | Result |
| --- | --- | --- | --- |
| `search_papers` | `ResearchTools.search_papers` | `query`, optional `limit` and `document_name` | Ranked citations without chunk text |
| `get_paper_metadata` | `ResearchTools.get_paper_metadata` | Exact indexed `document` filename | Structured metadata, or `null` if absent |
| `retrieve_evidence` | `ResearchTools.retrieve_evidence` | `query`, optional `limit` and `document_name` | Ranked chunk text, page, IDs, scores, and retrieval timings |
| `compare_papers` | `ResearchTools.compare_papers` | `question`, exact indexed `paper_names`, optional `limit_per_paper` | Evidence grouped by paper and explicit `missing_documents` |

For v1, `search_papers` does not expose the backend's optional metadata
filters, and `retrieve_evidence` does not expose `document_names`. Both can
be added later without changing the four core tools.

## Adapter validation

- Strip surrounding whitespace from questions, queries, and document names.
  Reject empty values and reject query/question text longer than 500 characters.
- `limit` defaults to the project's configured retrieval limit, clamped to
  1–10 for MCP callers. An explicit value outside 1–10 is rejected.
- `compare_papers` accepts 2–3 distinct filenames and a per-paper limit of
  1–3 chunks (default 3). Reject duplicate names after case-insensitive
  normalization rather than silently reducing the requested set.
- Document arguments are names of indexed papers, never filesystem paths.
  Resolve them through the indexed catalog or metadata store before calling
  the backend. Unknown names return a clear not-found result; for comparisons,
  preserve the backend's `missing_documents` field.
- Return structured, JSON-compatible data. Preserve `document`, `page`,
  `chunk_id`, raw `score`, and `hybrid_score`; do not invent citations.
  Backend failures should surface as tool errors without leaking local paths
  or credentials.

These limits apply at the MCP boundary. They do not change the existing
FastAPI endpoints or internal LangGraph tool quotas.

## Excluded operations

The v1 MCP server exposes no PDF upload, document deletion, index rebuild,
Qdrant write, filesystem browsing, arbitrary code execution, or Ollama
generation tool. It uses the existing Qdrant collection and local embedding
model in read-only retrieval paths. The adapter must not accept a client
supplied Qdrant URL, collection name, or model path.

## Local process boundary

The first server uses stdio and is launched by an MCP client on the same
machine as the project. It requires the project's configured Qdrant service
and embedding model. It does not open a public HTTP port or require cloud
credentials. Logs go to stderr; stdout is reserved for MCP protocol traffic.

The stdio entry point is `uv run python -m app.mcp_server`. It initializes
the read-only dependencies and registers exactly the four tools above.

## Acceptance criteria

1. An MCP client lists exactly the four tools above.
2. Calling each tool returns the same research data as its `ResearchTools`
   counterpart for equivalent valid inputs.
3. Empty, oversized, or out-of-range inputs fail before backend retrieval.
4. No tool can upload a PDF, delete a document, or modify the Qdrant index.
5. The server starts locally over stdio and returns evidence with document
   names and page numbers.

The live client acceptance run and reproduction command are recorded in
[`MCP_ACCEPTANCE.md`](MCP_ACCEPTANCE.md).
