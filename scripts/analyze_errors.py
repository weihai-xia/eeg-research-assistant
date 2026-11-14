"""Build a compact error-analysis report from retrieval and answer evaluations.

The report is deliberately based on checked-in JSONL artifacts, so it can be
run after any experiment without calling Ollama again.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path


def records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def latest(path: Path, *, task: str | None = None) -> dict | None:
    items = [item for item in records(path) if task is None or item.get("task") == task]
    return items[-1] if items else None


def topic(case_id: str) -> str:
    prefixes = {
        "conformer": "EEG Conformer / attention",
        "heegnet": "HEEGNet / domain alignment",
        "new_source_free": "source-free test-time adaptation",
        "new_riemannian": "Riemannian EEG",
        "new_hyperbolic": "hyperbolic representation learning",
        "new_hybra": "hyperbolic multimodal EEG",
        "new_latte": "EEG attention / multimodal learning",
        "new_spdim": "domain adaptation / normalization",
        "new_foundation": "foundation models / test-time adaptation",
        "new_seizure": "seizure domain adaptation",
        "eeg_emotion": "EEG emotion recognition",
    }
    for prefix, label in prefixes.items():
        if case_id.startswith(prefix):
            return label
    return "other"


def tokens(text: str) -> list[str]:
    stopwords = {
        "what", "which", "why", "how", "does", "are", "the", "for", "from",
        "with", "and", "that", "this", "used", "use", "main", "into", "their",
    }
    return [
        token.lower() for token in re.findall(r"[a-z][a-z0-9-]{2,}", text.lower())
        if token.lower() not in stopwords
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze failed retrieval and answer cases.")
    parser.add_argument("--retrieval", type=Path, default=Path("data/eval/experiment_results.jsonl"))
    parser.add_argument("--answers", type=Path, default=None, help="Answer JSONL; newest regression answer file by default")
    parser.add_argument("--negative-answers", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("data/eval/error_analysis.json"))
    parser.add_argument("--markdown", type=Path, default=Path("data/eval/error_analysis.md"))
    args = parser.parse_args()

    retrieval = latest(args.retrieval, task="retrieval")
    if retrieval is None:
        raise SystemExit("No retrieval experiment record found; run scripts.evaluate_retrieval first")
    answer_path = args.answers
    if answer_path is None:
        candidates = sorted(Path("data/eval").glob("regression_answers_*.jsonl"))
        answer_path = candidates[-1] if candidates else Path("data/eval/answer_results.jsonl")
    answer_rows = {str(row["id"]): row for row in records(answer_path)}
    negative_path = args.negative_answers or Path("data/eval/negative_answer_results.jsonl")
    negative_rows = records(negative_path)
    details = retrieval.get("cases_detail", [])

    retrieval_failures = [row for row in details if not row.get("passed", False)]
    top10_needed = [
        row for row in details
        if isinstance(row.get("first_relevant_rank"), int) and row["first_relevant_rank"] > 5
    ]
    low_rank_papers = Counter()
    bm25_terms = Counter()
    topic_stats: dict[str, Counter] = defaultdict(Counter)
    for row in details:
        case_topics = row.get("topics") or [topic(str(row["id"]))]
        for case_topic in case_topics:
            topic_stats[str(case_topic)]["total"] += 1
            topic_stats[str(case_topic)]["failed"] += int(not row.get("passed", False))
        for result in row.get("top_results", []):
            if not result.get("relevant", False):
                if result.get("rank", 99) <= 5:
                    low_rank_papers[result.get("document", "unknown")] += 1
                # Terms appearing in an early non-gold result are useful BM25
                # diagnostics (a heuristic, not a claim of causal attribution).
                for term in set(tokens(str(row.get("question", row["id"])))):
                    bm25_terms[term] += 1

    answer_failures = [row for row in answer_rows.values() if not row.get("passed", False)]
    false_refusals = [
        row for row in answer_rows.values()
        if not row.get("expected_refusal", False) and row.get("insufficient_evidence", False)
    ]
    for row in answer_failures:
        stats = topic_stats[topic(str(row["id"]))]
        stats["answer_failures"] += 1
        if not stats.get("total"):
            stats["total"] = sum(
                1 for answer_row in answer_rows.values() if topic(str(answer_row["id"])) == topic(str(row["id"]))
            )

    negative_false_accepts = [row for row in negative_rows if not row.get("insufficient_evidence", False)]
    report = {
        "timestamp": datetime.now(UTC).isoformat(),
        "inputs": {"retrieval": str(args.retrieval), "answers": str(answer_path), "negative_answers": str(negative_path)},
        "summary": {
            "retrieval_cases": len(details),
            "retrieval_failures": len(retrieval_failures),
            "answer_cases": len(answer_rows),
            "answer_failures": len(answer_failures),
            "false_refusals": len(false_refusals),
            "negative_false_accepts": len(negative_false_accepts),
            "top10_needed": len(top10_needed),
        },
        "failed_questions": retrieval_failures,
        "answer_failures": answer_failures,
        "false_refusals": false_refusals,
        "top10_needed": [
            {"id": row["id"], "first_relevant_rank": row["first_relevant_rank"]} for row in top10_needed
        ],
        "low_rank_papers": low_rank_papers.most_common(20),
        "bm25_suspect_keywords": bm25_terms.most_common(30),
        "topics": {
            name: {
                **stats,
                "retrieval_failure_rate": stats["failed"] / stats["total"] if stats["total"] else 0.0,
                "answer_failure_rate": stats.get("answer_failures", 0) / stats["total"] if stats["total"] else 0.0,
            }
            for name, stats in sorted(topic_stats.items())
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# RAG Error Analysis", "", f"Generated: {report['timestamp']}", "", "## Summary", ""]
    for key, value in report["summary"].items():
        lines.append(f"- {key}: {value}")
    lines += ["", "## Topics with failures", "", "| Topic | Cases | Retrieval failures | Answer failures | Answer failure rate |", "|---|---:|---:|---:|---:|"]
    for name, stats in report["topics"].items():
        lines.append(f"| {name} | {stats.get('total', 0)} | {stats.get('failed', 0)} | {stats.get('answer_failures', 0)} | {stats['answer_failure_rate']:.1%} |")
    lines += ["", "## Questions needing Top-10", ""]
    lines += [f"- `{row['id']}`: first relevant rank {row['first_relevant_rank']}" for row in report["top10_needed"]] or ["- None"]
    lines += ["", "## Low-ranked / early non-gold papers", ""]
    lines += [f"- `{paper}`: {count} occurrence(s)" for paper, count in report["low_rank_papers"]] or ["- None"]
    lines += ["", "## Suspected BM25 keywords", "", "These are heuristic indicators from terms in cases with early non-gold results.", ""]
    lines += [f"- `{term}`: {count}" for term, count in report["bm25_suspect_keywords"]] or ["- None"]
    lines += ["", "## Failed answers / possible false refusals", ""]
    lines += [f"- `{row['id']}`" for row in answer_failures] or ["- None"]
    lines += ["", "## Interpretation", "", "BM25 suspects are diagnostic signals, not proof that a single keyword caused an error. Inspect the corresponding top_results and rerun retrieval after changing weights or chunking."]
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    print(f"Wrote {args.markdown}")
    print(json.dumps(report["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
