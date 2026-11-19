# Agent Tool Contract

Milestone 6 starts with deterministic evidence tools before adding an LLM-driven
workflow. The implementation is in `app/agent_tools.py` and is deliberately
independent of Ollama or LangGraph.

## Tools

### `search_papers(query, ...)`

Returns compact ranked citations for a normal search. The result includes the
document, page, chunk ID, and score, but omits chunk text so it is suitable for
a lightweight routing step.

### `retrieve_evidence(query, ...)`

Returns the ranked evidence text plus retrieval timings. This is the tool an
answering node should use when it needs source content:

```json
{
  "query": "What is domain alignment?",
  "limit": 5,
  "evidence": [
    {
      "document": "paper.pdf",
      "page": 4,
      "chunk_id": "...",
      "score": 0.61,
      "text": "..."
    }
  ],
  "timings": {
    "embedding_ms": 12.4,
    "vector_ms": 8.1,
    "bm25_ms": 31.2,
    "rerank_ms": 0.4,
    "total_ms": 52.1
  }
}
```

### `compare_papers(question, paper_names, ...)`

Retrieves a fixed evidence quota independently for every requested paper. It
does not generate a comparison. A later workflow node can compare the returned
per-paper blocks while preserving coverage and citations.

Missing or unindexed paper names are returned in `missing_documents`; they are
never silently replaced with evidence from another paper.

## Design rules

- Tools return JSON-compatible dictionaries and lists.
- Tools do not call Ollama or mutate the vector store.
- Every multi-paper request has an explicit per-paper quota.
- Invalid empty queries and invalid comparison sizes fail early with `ValueError`.
- The existing `/ask` endpoint remains unchanged; these tools are an additive
  foundation for a later LangGraph workflow.

## Bounded workflow

`app/agent_workflow.py` combines the Query Router with these tools in a finite
state transition:

```text
route_query
  ├─ single        → metadata candidates → retrieve_evidence
  ├─ multi_hop     → compare_papers with a fixed per-paper quota
  ├─ multi_summary → compare_papers with a fixed per-paper quota
  └─ probe         → one evidence probe → promote once or stay single
```

The retrieval workflow never loops indefinitely. Its trace records the route,
tool steps, metadata candidates, and evidence so the generation node can be
audited. `AgentAnswerWorkflow` then consumes that trace, calls Ollama once for
generation, validates every Evidence label and its lexical support, and allows
at most one repair call when validation fails. The API exposes the trace at
`POST /agent/plan` and the generated result at `POST /agent/answer`.

Evidence retains its raw vector `score` and adds a `hybrid_score`. Refusal
gating uses `hybrid_score`, so exact lexical evidence for a rare method name is
not rejected solely because its embedding cosine score is low. Multi-paper
summaries return `partial_evidence` and `unsupported_documents` when one source
cannot support a sub-answer but other papers can still be summarized.

Two-paper comparisons use at most three chunks per paper by default; three-paper
summaries use at most two. These quotas are configurable with
`AGENT_COMPARISON_CHUNKS_PER_PAPER` and `AGENT_SUMMARY_CHUNKS_PER_PAPER` and
are further bounded by an API request's total `limit`. Agent answers include a
`generation_trace` containing the initial draft, validation failures, optional
single repair draft, and final validation failures for evaluation and debugging.

## Example wiring

```python
from app.agent_tools import ResearchTools

tools = ResearchTools(embedder=embedder, store=store, lexical_weight=0.5)
evidence = tools.retrieve_evidence("What is HHSW?")
comparison = tools.compare_papers(
    "Compare domain alignment strategies",
    ["heegnet.pdf", "latte.pdf"],
    limit_per_paper=3,
)
```
