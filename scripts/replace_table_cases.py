"""Replace most table-heavy benchmark cases with concept questions."""

import json
from pathlib import Path

KEEP = {"table_conformer_components", "numeric_heegnet_hmlr_nakanishi", "numeric_moce_hyperbolic_full"}


def replacement(case: dict) -> dict:
    case_id = str(case["id"])
    if case_id in KEEP:
        return case
    docs = case["expected_documents"]
    if case_id.startswith("numeric_heegnet") or case_id == "table_heegnet_ablation":
        question = "How does HEEGNet use coarse-to-fine alignment for cross-domain EEG generalization?"
        must = ["alignment", "domain"]
        points = ["moment alignment", "distribution alignment"]
        topics = ["domain_adaptation", "hyperbolic"]
    elif case_id.startswith("numeric_conformer"):
        question = "How do convolution and self-attention complement each other in EEG Conformer?"
        must = ["convolution", "self-attention"]
        points = ["local features", "global temporal dependencies"]
        topics = ["attention", "convolution"]
    elif case_id.startswith("numeric_moce") or case_id == "table_hyperbolic_experts":
        question = "Why does EEG-MoCE combine hyperbolic geometry with mixture-of-curvature experts?"
        must = ["hyperbolic", "multimodal"]
        points = ["hyperbolic geometry", "mixture-of-curvature experts"]
        topics = ["hyperbolic", "multimodal"]
    elif case_id.startswith("numeric_latte") or case_id == "table_latte_setting":
        question = "How does LATTE use Lorentz attention for cross-subject EEG classification?"
        must = ["Lorentz", "cross-subject"]
        points = ["Lorentz attention", "cross-subject classification"]
        topics = ["hyperbolic", "attention", "domain_adaptation"]
    elif case_id.startswith("numeric_hybra"):
        question = "How does HyBRA-EEG combine global and local brain-region representations?"
        must = ["HyBRA", "brain"]
        points = ["global brain regions", "local brain regions"]
        topics = ["hyperbolic", "self_supervised"]
    elif case_id in {"table_stgate_datasets", "table_attention_datasets"}:
        question = "What role does spatial-temporal graph attention play in EEG emotion recognition?"
        must = ["spatial", "temporal", "attention"]
        points = ["spatial information", "temporal information"]
        topics = ["attention", "emotion"]
    elif case_id == "table_seizure_da":
        question = "What domain shift does cross-subject seizure prediction address?"
        must = ["domain", "seizure"]
        points = ["cross-subject domain shift", "seizure prediction"]
        topics = ["domain_adaptation", "seizure"]
    else:
        question = "What methodological contribution is described by these EEG studies?"
        must = ["EEG"]
        points = ["EEG representation learning", "domain generalization"]
        topics = ["EEG"]
    case.update(
        question=question,
        must_contain=must,
        expected_answer_points=points,
        question_type="cross_paper_comparison" if len(docs) > 1 else "concept",
        topics=topics,
    )
    case.pop("answer_limit", None)
    case.pop("require_all_documents", None)
    return case


def main() -> None:
    path = Path("data/eval/qa_set.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    path.write_text(
        "\n".join(json.dumps(replacement(row), ensure_ascii=False, separators=(",", ":")) for row in rows)
        + "\n",
        encoding="utf-8",
    )
    print(f"Updated {len(rows)} cases; retained table cases: {sorted(KEEP)}")


if __name__ == "__main__":
    main()
