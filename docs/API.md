# API Reference

The EEG Research Assistant exposes a small HTTP API for grounded question answering and
incremental PDF management. The service is intended for local demos and private deployments;
place an authentication proxy in front of it before exposing it to the public internet.

## Base URLs and interactive documentation

With Docker Compose, the API listens on `http://localhost:8000`.

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
- Raw OpenAPI schema: `http://localhost:8000/openapi.json`

Every response includes an `X-Request-ID` header. Send your own request ID for easier log
correlation, or let the API generate one.

## Endpoints

### `GET /health`

Lightweight liveness check. It does not contact Qdrant or Ollama.

```json
{"status":"ok","environment":"container","model":"qwen3:4b-instruct"}
```

### `GET /ready`

Checks that the configured Qdrant collection exists and that the configured Ollama model is
available. Returns `200` when both dependencies are ready and `503` otherwise.

```json
{"status":"ready","dependencies":{"qdrant":"ok","ollama":"ok"}}
```

### `POST /ask`

Retrieve evidence and generate a citation-preserving answer.

Request body:

```json
{
  "question": "What is hyperbolic domain alignment?",
  "limit": 5,
  "document": "paper.pdf",
  "retrieval_mode": "auto"
}
```

`question` is required (1–2,000 characters). `limit` is optional and ranges from 1 to 10.
`document` restricts retrieval to one safe PDF filename. `retrieval_mode` accepts:

- `auto`: route ordinary questions and explicit multi-paper questions automatically;
- `single`: force single-paper retrieval;
- `multi_hop`: reserve evidence per paper and synthesize a comparison;
- `multi_summary`: produce source-by-source summaries for three or more papers.

Example response:

```json
{
  "answer": "The paper aligns domains ... [Evidence 1].",
  "sources": [
    {"document":"paper.pdf","page":4,"chunk_id":"...","score":0.61}
  ],
  "insufficient_evidence": false
}
```

The `sources` array is produced by the backend. Clients should display these citations rather
than attempting to infer source metadata from generated text.

### `POST /documents/ingest`

Upload and incrementally index one PDF without restarting the service. Send the PDF as the raw
request body with `Content-Type: application/pdf` and provide a filename in the query string or
the `X-Filename` header.

```bash
curl -X POST 'http://localhost:8000/documents/ingest?filename=new-paper.pdf' \
  -H 'Content-Type: application/pdf' \
  --data-binary @new-paper.pdf
```

Filenames must be simple PDF names (no path separators). The upload limit is 50 MB. Re-uploading
the same filename updates deterministic chunks instead of creating duplicates.

### `GET /documents`

List indexed papers and their page/chunk counts.

```json
[{"document":"paper.pdf","pages":8,"chunks":24}]
```

### `DELETE /documents/{document_name}`

Delete all indexed chunks for one PDF. The name must be a safe `.pdf` filename. Returns `404` if
the document is not indexed.

### `POST /agent/plan`

Inspect the bounded Milestone 6 workflow without invoking Ollama. The response
shows the Query Router decision, metadata candidates, selected tool steps, and
retrieved evidence or per-paper comparison blocks.

```bash
curl -X POST http://localhost:8000/agent/plan \
  -H 'Content-Type: application/json' \
  -d '{"question":"Compare HEEGNet and LATTE"}'
```

This endpoint is intended for debugging and demos. It is not an answer endpoint;
`POST /ask` remains the endpoint that performs grounded answer generation.

### `POST /agent/answer`

Run the bounded workflow and generate a citation-validated answer. The response
includes the selected route, tool steps, backend-owned sources, and whether the
single repair retry was used.

```bash
curl -X POST http://localhost:8000/agent/answer \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is hyperbolic domain alignment?"}'
```

The endpoint shares the same Evidence support checks as `/ask`: out-of-range,
uncited, or lexically unsupported claims are repaired once and then withheld if
still invalid.

Agent refusal gating uses an internal hybrid relevance score rather than only
the raw vector score. Multi-paper summaries may return `partial_evidence: true`
with `unsupported_documents` when only some requested papers lack
source-specific evidence.

For Agent comparison diagnostics, `/agent/answer` returns `generation_trace`
with the initial draft, validation failures, optional repair draft, and final
validation failures. Two-paper comparisons use at most three chunks per paper
by default; configure this with `AGENT_COMPARISON_CHUNKS_PER_PAPER`.

## Error responses

- `400`: invalid filename or empty upload body;
- `413`: PDF exceeds the 50 MB limit;
- `422`: request validation failure or invalid PDF content;
- `404`: requested indexed document does not exist;
- `503`: Ollama is unavailable, or `/ready` reports an unavailable dependency;
- `500`: unexpected server error. The response includes the request ID.

## Running the service

```bash
docker compose up -d --build
docker compose exec ollama ollama pull qwen3:4b-instruct
uv run python -m scripts.smoke_test_docker
```

For local development without the API container:

```bash
uv run uvicorn app.main:app --reload
```

See `.env.example` for `QDRANT_URL`, `OLLAMA_URL`, retrieval settings, `APP_ENV`, `LOG_LEVEL`,
and `CORS_ORIGINS`. For a deployment host, copy `.env.production.example` to `.env` and review
the bind addresses before starting. Do not commit credentials or expose an unauthenticated
production endpoint.

## Deployment checklist

1. Install Docker Engine and the Compose plugin on the host.
2. Copy `.env.production.example` to `.env`; set `CORS_ORIGINS` only to trusted frontend origins.
3. Start the stack with `docker compose up -d --build`.
4. Pull the configured Ollama model and index the required PDFs.
5. Wait for `GET /ready` to return `200`, then run the smoke test.
6. Put TLS, authentication, request-size limits, and rate limiting in a reverse proxy before
   allowing internet access.

The Compose services use persistent volumes for Ollama model weights and Qdrant storage. Back up
`data/qdrant` and the `ollama_models` volume before host migration or upgrades. `restart:
unless-stopped` brings services back after a daemon or host restart, but it does not replace
monitoring or backups.
