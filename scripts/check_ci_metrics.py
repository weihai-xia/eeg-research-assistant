"""Fail CI when checked-in evaluation metrics regress below project gates.

Live Qdrant/Ollama runs require the private PDF corpus and model cache, so the
default CI path validates the latest persisted evaluation artifacts. A local
or self-hosted job can produce fresh artifacts first and invoke this checker
with the same thresholds.
"""

import argparse
import json
from pathlib import Path


def load(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"Missing evaluation artifact: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Check persisted CI evaluation gates.")
    parser.add_argument("--retrieval", type=Path, default=Path("data/eval/experiment_results.jsonl"))
    parser.add_argument("--negative", type=Path, default=Path("data/eval/negative_answer_results.jsonl"))
    parser.add_argument("--min-recall", type=float, default=0.90)
    parser.add_argument("--min-refusal", type=float, default=1.0)
    args = parser.parse_args()

    retrieval = [row for row in load(args.retrieval) if row.get("task") == "retrieval"]
    if not retrieval:
        raise SystemExit("No retrieval experiment record found")
    latest_retrieval = retrieval[-1]
    recall = float(latest_retrieval.get("metrics", {}).get("recall_at_k", {}).get("10", 0.0))
    negative_paths = [args.negative]
    if args.negative.name == "negative_answer_results.jsonl":
        negative_paths.extend(sorted(args.negative.parent.glob("negative_answer_results_batch*.jsonl")))
    negative_rows_by_id = {
        str(row["id"]): row for path in negative_paths for row in load(path)
    }
    negative = list(negative_rows_by_id.values())
    refusal = sum(bool(row.get("insufficient_evidence")) for row in negative) / len(negative) if negative else 0.0
    print(f"Recall@10: {recall:.1%} (minimum {args.min_recall:.1%})")
    print(f"Negative refusal rate: {refusal:.1%} (minimum {args.min_refusal:.1%})")
    failures = []
    if recall < args.min_recall:
        failures.append("Recall@10 below threshold")
    if refusal < args.min_refusal:
        failures.append("negative refusal rate below threshold")
    if failures:
        raise SystemExit("CI evaluation failed: " + "; ".join(failures))
    print("CI evaluation gates passed")


if __name__ == "__main__":
    main()
