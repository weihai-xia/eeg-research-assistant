# Agent Evaluation

The Agent benchmark is stored at `data/eval/agent_qa_set.jsonl`. It evaluates
behavior that ordinary retrieval metrics cannot see:

- route and tool selection;
- allowed-paper scope;
- required-paper coverage for comparisons;
- refusal behavior for unsupported questions;
- bounded steps and duplicate-tool safety;
- final Evidence support after answer generation and repair.

Run the fast deterministic routing/tool safety check without Ollama:

```bash
HF_HUB_OFFLINE=1 uv run python -m scripts.evaluate_agent --plan-only
```

Run the complete workflow, including Ollama generation, refusal checks, and
final citation validation:

```bash
HF_HUB_OFFLINE=1 uv run python -m scripts.evaluate_agent
```

The full run is intentionally slower because each non-refusal case may call
Ollama. Split it across terminals with `--offset` and `--case-limit`, for
example:

```bash
uv run python -m scripts.evaluate_agent --offset 0 --case-limit 2
uv run python -m scripts.evaluate_agent --offset 2 --case-limit 3
```

Results are appended to `data/eval/agent_results.jsonl`; aggregate summaries are
written beside it as `agent_results_summary.jsonl`. A case passes only when its
expected route and tool policy are satisfied, its evidence stays within the
allowed papers, every required paper has evidence, and (for a full run) the
answer's refusal and citation-support checks pass.

`--max-steps` defaults to 4. This is a regression guard against accidental
open-ended loops or repeated retrieval calls.

For full runs, each result also stores `generation_trace`. Use this record to
diagnose a withheld comparison: it contains the initial draft, citation/template
validation failures, the one permitted repair draft, and final failures.
