# EEG Research Assistant — RAG & Agentic AI

This project includes the Milestone 1 retriever, the Milestone 2 local RAG API, the Milestone 3
retrieval-quality work, and the Milestone 5 containerized backend. It extracts PDF text page by
page, preserves citations, combines semantic and BM25 evidence from Qdrant, and uses a local
Ollama model to form an answer without allowing the model to invent sources.

## Architecture

```text
PDF → PyMuPDF page extraction → chunking → sentence-transformers embeddings
    → Qdrant → semantic search → evidence context → Ollama → answer + backend citations
```

`sentence-transformers/all-MiniLM-L6-v2` is deliberately used as a compact CPU baseline. It is
fast enough to learn with; later evaluation can justify replacing it with a scientific-domain or
multilingual retrieval model.

## Setup

1. Create the project environment and install dependencies:

   ```bash
   cd eeg-research-assistant
   uv venv
   uv sync --group dev
   ```

2. Start the API, Qdrant, and the local Ollama service with Docker Compose:

   ```bash
   docker compose up -d --build
   ```

   Qdrant's dashboard is then available at <http://localhost:6333/dashboard>.
   The API is available at <http://localhost:8000>; its first startup may download the
   configured embedding model into the persistent Hugging Face cache volume.

3. Download the RAG answer model once (about 2.5 GB):

   ```bash
   docker compose exec ollama ollama pull qwen3:4b-instruct
   ```

   For a deployment host, copy `.env.production.example` to `.env` before starting the stack.
   The production template keeps the API, Qdrant, and Ollama ports on loopback by default. Use a
   TLS reverse proxy and authentication before changing `API_BIND` to a public interface.

4. Copy one or more research PDFs to `data/papers/`.

5. Index a PDF:

   ```bash
   uv run python -m scripts.ingest data/papers/HEEGNet.pdf
   ```

   To index every PDF in the collection with one shared embedding model instance:

   ```bash
   HF_HUB_OFFLINE=1 uv run python -m scripts.ingest_all --quiet
   ```

   This is incremental and safe to rerun: deterministic chunk IDs make repeated indexing an
   upsert rather than duplicate points.

6. Search it:

   ```bash
   uv run python -m scripts.search "What is hyperbolic domain alignment?"
   ```

7. For local Python development, start the RAG API directly. The embedding model is loaded once
   at startup rather than once per question:

   ```bash
   uv run uvicorn app.main:app --reload
   ```

   If Docker Compose is running, skip this command and use the API already exposed on port 8000.

   Interactive API documentation is available at <http://localhost:8000/docs> (Swagger UI),
   <http://localhost:8000/redoc> (ReDoc), and <http://localhost:8000/openapi.json> (raw schema).
   The complete endpoint contract, request examples, error codes, and deployment notes are in
   [`docs/API.md`](docs/API.md).

   Run the Docker smoke test after the containers start:

   ```bash
   uv run python -m scripts.smoke_test_docker
   ```

   The smoke test waits for the embedding model to finish loading, then checks `/health`,
   `/ready`, request IDs, dependency status, and the indexed-document response. It intentionally
   does not call `/ask`, so it remains fast and does not spend time generating an Ollama answer.

   The API exposes `GET /health` as a lightweight liveness check and `GET /ready` as a
   dependency readiness check. `/ready` returns HTTP 503 until the configured Qdrant collection
   and Ollama model are available. Application logs are emitted as JSON and include a request ID,
   route, status code, and request duration. Set `APP_ENV`, `LOG_LEVEL`, and `CORS_ORIGINS` in the
   environment when running outside local development.

   Ask a question in another terminal:

   ```bash
   curl http://localhost:8000/ask \
     -H 'Content-Type: application/json' \
     -d '{"question":"What is DSMDBN in HEEGNet?"}'
   ```

   Retrieval mode defaults to `auto`. The lightweight Query Router keeps ordinary
   questions on the single-hop path and routes explicit two-paper comparisons to the
   multi-hop path. Questions naming three or more known papers use `multi_summary`,
   which returns source-by-source evidence without forcing a fragile global comparison.
   Ambiguous questions are probed before promotion. You can override it with
   `retrieval_mode: "single"`, `"multi_hop"`, or `"multi_summary"`:

   ```bash
   curl http://localhost:8000/ask \
     -H 'Content-Type: application/json' \
     -d '{"question":"Compare HEEGNet and LATTE domain adaptation", "retrieval_mode":"multi_hop"}'
   ```

   Multi-hop retrieval reserves evidence slots for both papers, produces one grounded
   note per paper, and then synthesizes a comparison. Three-paper summaries use the
   same evidence allocation but omit the synthesis step. Single-hop queries use the
   existing path and do not incur this extra context assembly.

   Restrict retrieval to one indexed paper with the optional `document` field:

   ```bash
   curl http://localhost:8000/ask \
     -H 'Content-Type: application/json' \
     -d '{"question":"What is DSMDBN?","document":"ICLR-2026-heegnet-hyperbolic-embeddings-for-eeg-Paper-Conference.pdf"}'
   ```

   Upload and index another PDF without restarting the API:

   ```bash
   curl -X POST 'http://localhost:8000/documents/ingest?filename=new-paper.pdf' \
     -H 'Content-Type: application/pdf' \
     --data-binary @/path/to/new-paper.pdf
   ```

   Re-uploading the same filename updates its deterministic chunks rather than adding duplicates.

   Manage indexed documents:

   ```bash
   curl http://localhost:8000/documents
   curl -X DELETE http://localhost:8000/documents/new-paper.pdf
   ```

   `GET /documents` reports chunk/page counts. `DELETE /documents/{name}` removes every chunk
   belonging to that PDF and returns `404` when it is not indexed.

   Deployment notes, environment variables, persistent-volume behavior, and the production
   checklist are documented in [`docs/API.md`](docs/API.md).

## Static demo page

The frontend demo in [`demo/`](demo/) displays five precomputed, verified Agent
evaluation results from [`data/demo/examples.json`](data/demo/examples.json). It
introduces the LangGraph, Qdrant/BM25, and Ollama stack, then shows the detailed
RAG/Agent route before question selection, recorded answers, clickable Evidence
citations, and expandable PDF passages. It is a
static page: visitors cannot submit new questions, and the deployed page needs
no API, Qdrant, or Ollama service.

Build and preview it locally:

```bash
python3 -m scripts.build_demo_site
python3 -m http.server 8765 --directory dist
```

Open <http://localhost:8765>. The `dist/` directory contains only the page
assets and a copy of the curated JSON; it can be published by a static hosting
service. Run the build command again after updating the source page or examples.

## Local MCP server

The read-only MCP server exposes `search_papers`, `get_paper_metadata`,
`retrieve_evidence`, and `compare_papers` over stdio. An MCP client starts the
server as a local child process; the server does not open an HTTP port. It
needs the project's Python dependencies, the configured embedding model, and
**a running local Qdrant service with indexed papers**. Ollama and the API
container are not required for these four retrieval tools.

From the project directory, prepare and check the local services:

```bash
uv sync --group dev
docker compose up -d qdrant
HF_HUB_OFFLINE=1 uv run python -m scripts.ingest_all --quiet  # if papers are not indexed yet
HF_HUB_OFFLINE=1 uv run python -m scripts.verify_mcp
```

Omit `HF_HUB_OFFLINE=1` when the embedding model is not cached yet and must be
downloaded. The verification starts the Server through the official Python MCP
client, discovers the four tools, checks invalid inputs and backend parity,
and retrieves HEEGNet test-time alignment evidence. You can start the Server
directly with `uv run python -m app.mcp_server`; it waits on stdio for an MCP
client, so an interactive terminal will not show an answer.

For Codex, add the stdio server once. Replace the project path with your own
absolute path if it differs:

```bash
codex mcp add eeg-research \
  --env HF_HUB_OFFLINE=1 \
  --env QDRANT_URL=http://127.0.0.1:6333 \
  -- uv run --directory /home/weihai/rag_proj/eeg-research-assistant \
     python -m app.mcp_server
codex mcp list
```

Codex stores this client configuration in `~/.codex/config.toml` and shares it
with its CLI and IDE extension. The `--directory` option makes the launch work
even when the client starts from another directory. Set `QDRANT_URL` to the
address reachable from the client process if it differs from the local default.

Example MCP tool call after connection:

```text
retrieve_evidence({
  "query": "Which alignment does HEEGNet apply at test time, and why?",
  "document_name": "ICLR-2026-heegnet-hyperbolic-embeddings-for-eeg-Paper-Conference.pdf",
  "limit": 5
})
```

The response includes `document`, `page`, `chunk_id`, `score`, `hybrid_score`,
and passage `text`; check the cited PDF page before using a claim. Other MCP
clients can launch the same stdio command with the same environment variables.
The tool contract and write restrictions are in
[`docs/MCP_V1_SCOPE.md`](docs/MCP_V1_SCOPE.md); the live acceptance result is
in [`docs/MCP_ACCEPTANCE.md`](docs/MCP_ACCEPTANCE.md).

## Agent tool foundation

Milestone 6 begins with deterministic tools in [`app/agent_tools.py`](app/agent_tools.py):

- `search_papers`: compact ranked citations for routing;
- `retrieve_evidence`: evidence text plus retrieval timings;
- `compare_papers`: fixed evidence quota per requested paper.

These tools do not call Ollama or mutate Qdrant, so they can be tested independently. Their JSON contract and wiring example are documented in
[`docs/AGENT_TOOLS.md`](docs/AGENT_TOOLS.md).

Paper-level metadata is available through [`app/metadata.py`](app/metadata.py). It loads the
catalog, deduplicates PDF filenames, and exposes title/year/DOI plus deterministic topic, task,
dataset, and method facets. See [`docs/PAPER_METADATA.md`](docs/PAPER_METADATA.md). Metadata
filters can narrow the candidate papers before chunk retrieval.

The bounded Milestone 6 workflow is available at `POST /agent/plan`. It exposes the selected
route and tool trace without generating an answer, which makes routing and evidence selection
auditable before adding an LLM generation node. See [`docs/AGENT_TOOLS.md`](docs/AGENT_TOOLS.md).

`POST /agent/answer` runs the same bounded route, sends its evidence to Ollama, and applies the
existing citation support validator with at most one repair retry. LangGraph orchestrates the
route, probe, paper resolution, single-paper or comparison retrieval, generation, validation,
optional repair, and final response nodes with explicit conditional edges. `/ask` remains the simpler
direct RAG endpoint.

```mermaid
flowchart LR
    Q[Question] --> R[Route]
    R -->|ambiguous| P[Probe]
    R --> D[Resolve papers]
    P -->|multi source| D
    P -->|single source| C[Complete plan]
    D -->|one paper| S[Single-paper retrieval]
    D -->|multiple papers| M[Per-paper comparison retrieval]
    S --> C
    M --> C
    C --> E{Enough evidence?}
    E -->|no| F[Finish with refusal]
    E -->|yes| G[Generate]
    G --> V{Citation validation}
    V -->|pass| F
    V -->|fail| X[Repair once]
    X --> F
```

Both Agent endpoints include a `graph_trace` containing node names, elapsed milliseconds,
the selected route, evidence counts, citation validation failures, and whether repair ran.
For example, a two-paper comparison follows `route → resolve_papers → compare_papers →
complete → retrieve → generate → validate → finish` when its first draft passes validation.
Node durations vary with the local Qdrant and Ollama services.

One measured `/agent/plan` comparison trace (HEEGNet versus LATTE) returned:

```json
[
  {"node": "route", "elapsed_ms": 1.06, "route": "multi_hop"},
  {"node": "resolve_papers", "elapsed_ms": 271.14, "route": "multi_hop"},
  {"node": "compare_papers", "elapsed_ms": 592.81, "evidence_count": 6},
  {"node": "complete", "elapsed_ms": 0.29, "evidence_count": 6}
]
```

The five-case Agent evaluation on 2026-11-26 passed 5/5 with real Ollama generation.
See `data/eval/agent_langgraph_20261126.jsonl` for individual answers and
`data/eval/agent_langgraph_20261126_summary.jsonl` for aggregate metrics.

An expanded 11-case Agent evaluation on 2026-11-26 passed 9/11 with real Ollama
generation. Route choice, tool policy, document scope, source coverage, and loop
safety were 11/11. Two answers were withheld after citation repair:
`agent_single_heegnet_test_time` included a citation-meta statement that the
validator could not ground, and `agent_compare_heegnet_hybra` repeated an
uncited limitation claim. The evaluation checks refusal behavior and citation
validation; it does not independently grade answer semantics. Every case has a
saved `graph_trace` in `data/eval/agent_expanded_answers_20261126.jsonl`.

Requests missing evidence for a named paper currently finish with an explicit refusal.
Human review and persistent checkpoints are deferred until a user-facing review decision
is added; routine read-only questions do not require pause or resume.

Run the Agent-specific evaluation set with:

```bash
HF_HUB_OFFLINE=1 uv run python -m scripts.evaluate_agent --plan-only
```

This fast mode checks route/tool choice, paper scope, per-paper coverage, and loop safety. The
full command also calls Ollama and checks refusal behavior plus final citation support. See
[`docs/AGENT_EVALUATION.md`](docs/AGENT_EVALUATION.md).

8. Evaluate retrieval on the checked-in EEG question set:

   ```bash
   uv run python -m scripts.evaluate_retrieval
   ```

   The dataset is stored at `data/eval/qa_set.jsonl`. It checks whether the retrieved top-k
   chunks contain the expected paper and page; it does not judge the wording of an LLM answer.

   Retrieval first fetches a wider candidate pool and then applies a lightweight lexical reranker
   on top of semantic scores. This helps queries whose key terms occur in a lower-ranked chunk.

   Retrieval now also performs BM25 keyword search over the indexed payloads and combines the
   keyword and vector rankings with reciprocal rank fusion. This is useful for exact terms such as
   `HHSW`, `DSMDBN`, dataset names, and formula symbols.

   The production retrieval defaults are configurable through environment variables:

   | Variable | Default | Purpose |
   | --- | ---: | --- |
   | `RETRIEVAL_LIMIT` | `10` | Evidence chunks returned after reranking |
   | `MIN_RETRIEVAL_SCORE` | `0.40` | Minimum top-result score before answering |
   | `LEXICAL_WEIGHT` | `0.50` | BM25/keyword weight in the final reranker |

   On the expanded 33-question benchmark over 103 indexed papers, `RETRIEVAL_LIMIT=10` and
   `LEXICAL_WEIGHT=0.50` produced the following formal metrics:

   | Metric | Result |
   | --- | ---: |
   | Recall@1 | 45.5% |
   | Recall@3 | 84.8% |
   | Recall@5 | 97.0% |
   | Recall@10 | 100.0% |
   | Strict Hit@10 (document + page + keywords) | 100.0% |
   | MRR (document + page) | 0.6566 |

   A limit of 8 achieved 32/33 strict recall. The lowest passing top-result score was about 0.43,
   so the threshold was lowered from 0.45 to 0.40 to avoid incorrectly returning an
   insufficient-evidence answer for valid low-score evidence. The evaluator supports custom
   cutoffs, for example `uv run python -m scripts.evaluate_retrieval --ks 1 3 5 10`.

   Append a self-contained experiment record (configuration, aggregate metrics, and per-case
   outcomes) to the experiment log:

   ```bash
   HF_HUB_OFFLINE=1 uv run python -m scripts.evaluate_retrieval \
     --experiment-output data/eval/experiment_results.jsonl
   ```

   The checked-in evaluation corpus retains 100 positive questions, but the primary
   benchmark intentionally uses 38 reliable cases: 33 single-paper concept questions
   and 5 curated two-paper comparisons. It excludes table/numeric questions, broad
   comparisons with ambiguous answer criteria, and three-paper stress cases. Include
   the full experimental corpus explicitly when diagnosing those capabilities:

   ```bash
   HF_HUB_OFFLINE=1 uv run python -m scripts.evaluate_retrieval \
     --include-experimental
   ```

   Answer-quality evaluation supports the same `--experiment-output` option. Each record stores
   the embedding model, chunk configuration, retrieval settings, Ollama model, dataset, timestamp,
   and aggregate results, so later experiments can be compared without relying on terminal logs.

   Run the automatic regression gate:

   ```bash
   HF_HUB_OFFLINE=1 uv run python -m scripts.run_regression
   ```

   The command runs retrieval metrics, the positive answer set, and the negative/refusal set. It
   exits with status 0 only when retrieval recall is at least 90%, positive answer quality is at
   least 85%, mean semantic score is at least 0.30, and every negative case is correctly refused.
   Use `--skip-answers` for a fast
   retrieval-only check. Run summaries are appended to `data/eval/regression_results.jsonl`.

   Measure retrieval and generation latency by indexed-paper count:

   ```bash
   HF_HUB_OFFLINE=1 uv run python -m scripts.benchmark_latency \
     --corpus-sizes 10 25 50 0 --with-ollama
   ```

   The benchmark records embedding, vector search, BM25, reranking, retrieval, Ollama generation,
   and total response time (mean, p50, and p95) in `data/eval/latency_results.jsonl`. In the latest
   CPU run, retrieval over 103 papers averaged about 1.4 s, with BM25 accounting for about 1.3 s;
   local Ollama generation dominated total latency at roughly 87–101 s per answer.

   Benchmark the online routing scenarios and Ollama warm-up behavior:

   ```bash
   HF_HUB_OFFLINE=1 uv run python -m scripts.benchmark_latency_scenarios \
     --runs 2
   ```

   This records one first request and subsequent warm request for a single-paper answer, a
   two-paper comparison, and a three-paper summary. Each record includes retrieval time,
   per-paper source extraction, synthesis, repair, generation, total response time, and mean,
   p50, and p95 summaries. The first request is a process-level warm-up measurement; it is not
   guaranteed to unload a model that was already resident in Ollama.

   Evaluate generated answers (this calls the local Ollama model and may take several minutes):

   ```bash
   HF_HUB_OFFLINE=1 uv run python -m scripts.evaluate_answers
   ```

   This checks expected answer points, evidence citations, and the evidence-sufficiency flag.
   It also computes a local embedding similarity between each expected answer point and the
   closest answer sentence, so paraphrases can pass without relying on exact string matching.
   The default semantic threshold is `0.35`; override it with `--semantic-threshold`.
   The API also performs backend-side Evidence support validation: every substantive sentence or
   cited paragraph must use an in-range Evidence label, and its content terms must overlap the
   cited chunk.

   Negative/refusal cases are stored separately and require the system to set
   `insufficient_evidence=true`:

   ```bash
   HF_HUB_OFFLINE=1 uv run python -m scripts.evaluate_answers \
     --dataset data/eval/negative_qa_set.jsonl
   ```

   The current eight negative cases achieved 8/8 correct refusals. This includes both obviously
   unrelated questions and questions containing terms that retrieve similar but irrelevant EEG
   papers.
   This catches answers that use a valid citation number for an unrelated or fabricated claim.

   Generate an error-analysis report from the latest retrieval and answer artifacts:

   ```bash
   HF_HUB_OFFLINE=1 uv run python -m scripts.evaluate_retrieval \
     --experiment-output data/eval/experiment_results.jsonl
   HF_HUB_OFFLINE=1 uv run python -m scripts.analyze_errors
   ```

   The report is written to `data/eval/error_analysis.md` (and JSON). It groups
   failures by topic, lists low-ranked non-gold papers, identifies questions whose
   first relevant chunk appears only in Top-10, reports possible false refusals, and
   counts query terms associated with early non-gold results as BM25 diagnostics.
   The keyword list is heuristic and should guide inspection rather than be treated
   as causal proof.

   The benchmark currently contains 100 positive questions and 20 negative/refusal
   questions. The positive set includes single-paper, cross-paper comparison,
   table/numeric, and three-or-more-paper multi-hop cases. Each extended case includes
   `question_type` and `topics` metadata so metrics can be sliced by task family.
   Multi-hop cases can set `require_all_documents=true`: standard Recall@k still means
   at least one gold evidence item was retrieved, while `All-evidence Recall@k` reports
   whether every required paper was retrieved. On the 100-question baseline, Recall@10
   is 95.0% and All-evidence Recall@10 is 80.0%; the latter identifies the remaining
   multi-hop retrieval work rather than hiding it behind a single-document hit.

   The 20 negative questions have been evaluated in five CPU/Ollama batches with 20/20
   correct refusals and 20/20 citation checks. The 21 multi-hop/cross-paper answer cases
   were also evaluated in three batches. The current baseline is 0/21 fully passing:
   18/21 produced valid citations, but the answers commonly omitted one required paper
   or were correctly conservative because the combined context did not contain all
   requested evidence. Batch outputs are stored as `data/eval/negative_answer_results_batch*.jsonl`
   and `data/eval/multihop_answer_results_batch*.jsonl`.

   After enabling the Query Router and document-quota retrieval, the 21 multi-hop
   answers were rerun in three batches: 1/21 fully passed, 16/21 passed citation
   validation, and the mean semantic score was 0.2736. This is an intentionally strict
   baseline for the next improvement: document-aware candidate selection and grouped
   context assembly still need to be strengthened before these questions should be
   used as a quality gate.

   Continuous integration is defined in `.github/workflows/ci.yml`. Every push and
   pull request runs Ruff, pytest, and the persisted retrieval/refusal regression
   gates. CI fails when Recall@10 is below 90% or the negative refusal rate is below
   100%:

   ```bash
   HF_HUB_OFFLINE=1 uv run python -m scripts.check_ci_metrics
   ```

   The public CI job checks the latest committed evaluation artifacts because the
   full PDF corpus and Ollama model are not stored in the repository. On a
   self-hosted runner with Qdrant, PDFs, and Ollama available, run
   `scripts.run_regression` first and then invoke the same gate to validate fresh
   results.

   Compare chunking strategies without changing the production Qdrant collection:

   ```bash
   HF_HUB_OFFLINE=1 uv run python -m scripts.compare_chunks
   ```

   On the original 8-question benchmark, the comparison produced:

   | Chunk size / overlap | Indexed chunks | Recall |
   | --- | ---: | ---: |
   | 500 / 100 | 688 | 8/8 (100%) |
   | 800 / 150 | 431 | 8/8 (100%) |
   | 1200 / 200 | 287 | 7/8 (87.5%) |

   The production default remains `800/150`: it matches the smaller chunks on this benchmark
   while creating substantially fewer vectors and keeping the context less fragmented.

   Compare embedding models with the same chunking and benchmark:

   ```bash
   HF_HUB_OFFLINE=1 uv run python -m scripts.compare_embeddings
   ```

   The script skips models that are not cached or cannot be downloaded. It never changes the
   production collection; re-indexing is only justified after a model wins on the benchmark.

## Verify

Run unit tests before using a real database:

```bash
uv run pytest
```

For a manual retrieval check, use a concept explicitly defined in an indexed paper. Confirm that a
top result includes the expected paper and page. Then try an unrelated question and inspect the
results: vector search always returns nearest chunks, even when no chunk is genuinely good evidence.

## Current scope

- Included: PDF extraction, metadata preservation, chunking, local embeddings, Qdrant storage,
  semantic retrieval, BM25 hybrid retrieval, reciprocal-rank fusion, lexical reranking, local
  Ollama generation, backend-derived citations, FastAPI, document management, batch indexing,
  chunk/embedding comparisons, systematic evaluation tooling, and a local read-only MCP server.
- Deferred: dedicated structured experiment-result tools.
