# Local MCP client acceptance

Verified on 2026-11-30 with the project's live Qdrant collection and the
official Python MCP SDK client over stdio. The client launched
`python -m app.mcp_server` as a child process; it did not use an in-process
shortcut.

Run the same check with:

```bash
docker compose up -d qdrant
HF_HUB_OFFLINE=1 uv run python -m scripts.verify_mcp
```

## Results

| Check | Result |
| --- | --- |
| Tool discovery | Exactly `search_papers`, `get_paper_metadata`, `retrieve_evidence`, and `compare_papers` |
| Invalid inputs | Empty and 501-character queries, `limit=11`, one-paper comparison, and a path-like document name returned explicit tool errors |
| Backend parity | Metadata matched exactly; search, evidence retrieval, and comparison returned the same ordered document/page/chunk IDs and scores as `ResearchTools` |
| Read-only surface | No upload, delete, or index-write tool was listed |
| HEEGNet question | The evidence retrieval returned the relevant passage from page 6 of the indexed HEEGNet PDF |

The test question was: “Which alignment does HEEGNet apply at test time, and
why?” The page 6 result had chunk ID
`8d3a74a4-3237-5f99-8376-fb1de2cc8967`. Its text says that HEEGNet uses
only moment alignment at test time because the source data are typically
sufficiently diverse to capture task-relevant EEG variability. The MCP tool
returned the PDF filename, page, chunk ID, scores, and passage text for the
client to verify.

Retrieval timings are expected to vary between the MCP and direct backend
calls; the parity check compares the research data and scores. The check does
not call Ollama or assess generated answers.
