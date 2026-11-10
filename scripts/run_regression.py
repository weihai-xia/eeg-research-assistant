"""Run the repeatable Milestone 4 retrieval and answer regression checks."""

import argparse
import json
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


def run(command: list[str]) -> str:
    print("$", " ".join(command))
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if result.stdout:
        print(result.stdout, end="")
    if result.returncode != 0 and result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    if result.returncode != 0:
        raise SystemExit(result.returncode)
    return result.stdout


def parse_answer_quality(output: str) -> tuple[int, int]:
    match = re.search(r"Answer quality:\s+(\d+)/(\d+)", output)
    if not match:
        raise ValueError("Could not parse answer quality from evaluator output")
    return int(match.group(1)), int(match.group(2))


def parse_semantic_score(output: str) -> float:
    match = re.search(r"Mean semantic score:\s+([0-9.]+)", output)
    if not match:
        raise ValueError("Could not parse semantic score from evaluator output")
    return float(match.group(1))


def parse_retrieval_recall(output: str) -> tuple[int, int]:
    match = re.search(r"^Recall@10:\s+(\d+)/(\d+)", output, flags=re.MULTILINE)
    if not match:
        raise ValueError("Could not parse Recall@10 from evaluator output")
    return int(match.group(1)), int(match.group(2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EEG RAG regression evaluation.")
    parser.add_argument("--skip-answers", action="store_true", help="Only run retrieval checks")
    parser.add_argument(
        "--answer-limit",
        type=int,
        default=5,
        help="Evidence chunks sent to Ollama for answer checks",
    )
    parser.add_argument("--min-retrieval", type=float, default=0.90)
    parser.add_argument("--min-answers", type=float, default=0.85)
    parser.add_argument("--min-semantic", type=float, default=0.30)
    parser.add_argument(
        "--log",
        type=Path,
        default=Path("data/eval/regression_results.jsonl"),
    )
    args = parser.parse_args()

    python = sys.executable
    retrieval_output = run(
        [
            python,
            "-m",
            "scripts.evaluate_retrieval",
            "--experiment-output",
            "data/eval/experiment_results.jsonl",
        ]
    )
    retrieval_passed, retrieval_total = parse_retrieval_recall(retrieval_output)
    retrieval_quality = retrieval_passed / retrieval_total

    answer_metrics: dict[str, object] | None = None
    if not args.skip_answers:
        # Use a run-specific output so an old result file cannot silently cause
        # the regression evaluator to skip cases.
        run_output = Path("data/eval") / f"regression_answers_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.jsonl"
        answer_output = run(
            [
                python,
                "-m",
                "scripts.evaluate_answers",
                "--limit",
                str(args.answer_limit),
                "--output",
                str(run_output),
                "--experiment-output",
                "data/eval/experiment_results.jsonl",
            ]
        )
        answer_passed, answer_total = parse_answer_quality(answer_output)
        semantic_score = parse_semantic_score(answer_output)
        answer_metrics = {
            "passed": answer_passed,
            "total": answer_total,
            "quality": answer_passed / answer_total,
            "mean_semantic_score": semantic_score,
            "output": str(run_output),
        }

        negative_output_path = Path("data/eval") / f"regression_negative_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.jsonl"
        negative_output = run(
            [
                python,
                "-m",
                "scripts.evaluate_answers",
                "--dataset",
                "data/eval/negative_qa_set.jsonl",
                "--limit",
                str(args.answer_limit),
                "--output",
                str(negative_output_path),
                "--experiment-output",
                "data/eval/experiment_results.jsonl",
            ]
        )
        negative_passed, negative_total = parse_answer_quality(negative_output)
        answer_metrics["negative_refusal"] = {
            "passed": negative_passed,
            "total": negative_total,
            "quality": negative_passed / negative_total,
            "output": str(negative_output_path),
        }

    passed = retrieval_quality >= args.min_retrieval
    if answer_metrics is not None:
        passed = passed and float(answer_metrics["quality"]) >= args.min_answers
        passed = passed and float(answer_metrics["mean_semantic_score"]) >= args.min_semantic
        negative = answer_metrics["negative_refusal"]
        passed = passed and float(negative["quality"]) == 1.0

    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "passed": passed,
        "thresholds": {
            "min_retrieval": args.min_retrieval,
            "min_answers": args.min_answers,
            "min_semantic": args.min_semantic,
        },
        "retrieval": {
            "passed": retrieval_passed,
            "total": retrieval_total,
            "quality": retrieval_quality,
        },
        "answers": answer_metrics,
    }
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("a", encoding="utf-8") as file:
        json.dump(record, file, ensure_ascii=False)
        file.write("\n")
    print(f"REGRESSION {'PASS' if passed else 'FAIL'}")
    print(f"Regression record appended to {args.log}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
