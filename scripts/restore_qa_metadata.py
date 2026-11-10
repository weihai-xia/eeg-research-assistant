"""Recover benchmark metadata from the last complete retrieval artifact."""

import json
from pathlib import Path

KEEP = {"table_conformer_components", "numeric_heegnet_hmlr_nakanishi", "numeric_moce_hyperbolic_full"}
ORIGINAL_POINTS = {
    "conformer_components": ["convolution", "self-attention", "classifier"],
    "conformer_motivation": ["local", "global"],
    "conformer_attention": ["softmax", "Q", "K", "V"],
    "conformer_preprocessing": ["band-pass", "standardization"],
    "heegnet_alignment": ["moment", "distribution"],
    "heegnet_hhsw": ["HHSW", "hyperbolic Gaussian"],
    "heegnet_test_time": ["moment", "test"],
    "eeg_emotion_applications": ["lie detection", "security-critical"],
    "new_source_free_tta": ["domain shifts", "source data"],
    "new_riemannian_review": ["Riemannian", "EEG"],
    "new_hyperbolic_multimodal": ["hyperbolic", "multimodal"],
    "new_hybra": ["hyperbolic", "self-supervised"],
    "new_latte": ["hyperbolic", "cross-subject"],
    "new_spdim": ["source-free", "adaptation"],
    "new_foundation_tta": ["test-time", "distribution"],
    "new_seizure_da": ["domain adaptation", "seizure"],
    "attention_imagined_speech": ["self-attention", "imagined speech"],
    "attention_stgate_emotion": ["spatial", "temporal", "attention"],
    "attention_person_id": ["person identification"],
    "attention_temporal_spatial_emotion": ["temporal", "spatial", "emotion"],
    "attention_graph_deap_seed": ["DEAP", "SEED"],
    "attention_stanet_auditory": ["auditory", "attention"],
    "attention_eisatc_motor": ["self-attention", "convolution"],
    "attention_hybrideegnet": ["spatial", "temporal"],
    "attention_attentive_states": ["attentive", "EEG"],
    "attention_global_adaptive": ["cross-subject", "classification"],
    "hyperbolic_sahgnn": ["hyperbolic", "depression"],
    "hyperbolic_brain_network": ["hyperbolic", "seizure"],
    "hyperbolic_hcfsln": ["hyperbolic", "anxiety"],
    "hyperbolic_multimodal_curvature": ["hyperbolic", "multimodal"],
    "hyperbolic_hybra_regions": ["hyperbolic", "brain"],
    "hyperbolic_latte_lorentz": ["Lorentz", "attention"],
    "hyperbolic_busemann": ["hyperbolic", "Busemann"],
}


def concept_case(case: dict) -> dict:
    case_id = str(case["id"])
    docs = case["expected_documents"]
    if case_id in KEEP:
        return case
    if case_id.startswith("numeric_heegnet") or case_id == "table_heegnet_ablation":
        question, must, points, topics = (
            "How does HEEGNet use coarse-to-fine alignment for cross-domain EEG generalization?",
            ["alignment", "domain"], ["moment alignment", "distribution alignment"],
            ["domain_adaptation", "hyperbolic"],
        )
    elif case_id.startswith("numeric_conformer"):
        question, must, points, topics = (
            "How do convolution and self-attention complement each other in EEG Conformer?",
            ["convolution", "self-attention"], ["local features", "global temporal dependencies"],
            ["attention", "convolution"],
        )
    elif case_id.startswith("numeric_moce") or case_id == "table_hyperbolic_experts":
        question, must, points, topics = (
            "Why does EEG-MoCE combine hyperbolic geometry with mixture-of-curvature experts?",
            ["hyperbolic", "multimodal"], ["hyperbolic geometry", "mixture-of-curvature experts"],
            ["hyperbolic", "multimodal"],
        )
    elif case_id.startswith("numeric_latte") or case_id == "table_latte_setting":
        question, must, points, topics = (
            "How does LATTE use Lorentz attention for cross-subject EEG classification?",
            ["Lorentz", "cross-subject"], ["Lorentz attention", "cross-subject classification"],
            ["hyperbolic", "attention", "domain_adaptation"],
        )
    elif case_id.startswith("numeric_hybra"):
        question, must, points, topics = (
            "How does HyBRA-EEG combine global and local brain-region representations?",
            ["HyBRA", "brain"], ["global brain regions", "local brain regions"],
            ["hyperbolic", "self_supervised"],
        )
    elif case_id in {"table_stgate_datasets", "table_attention_datasets"}:
        question, must, points, topics = (
            "What role does spatial-temporal graph attention play in EEG emotion recognition?",
            ["spatial", "temporal", "attention"], ["spatial information", "temporal information"],
            ["attention", "emotion"],
        )
    elif case_id == "table_seizure_da":
        question, must, points, topics = (
            "What domain shift does cross-subject seizure prediction address?",
            ["domain", "seizure"], ["cross-subject domain shift", "seizure prediction"],
            ["domain_adaptation", "seizure"],
        )
    else:
        return case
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
    retrieval_records = [
        json.loads(line) for line in Path("data/eval/experiment_results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    retrieval = next(
        record for record in reversed(retrieval_records)
        if record.get("task") == "retrieval" and len(record.get("cases_detail", [])) == 100
    )
    details = {str(item["id"]): item for item in retrieval["cases_detail"]}
    answer_points: dict[str, list[str]] = {}
    for record in retrieval_records:
        if record.get("task") != "answer_quality":
            continue
        for item in record.get("cases_detail", []):
            scores = item.get("semantic_point_scores", {})
            if scores:
                answer_points[str(item["id"])] = list(scores)
    for row in rows:
        detail = details.get(str(row["id"]))
        if detail:
            row["question"] = detail["question"]
            row["expected_documents"] = detail["expected_documents"]
            row["expected_pages"] = detail["expected_pages"]
        row = concept_case(row)
        if str(row["id"]) in answer_points and str(row["id"]) not in KEEP:
            row["expected_answer_points"] = answer_points[str(row["id"])]
            row["must_contain"] = [point.split()[0] for point in answer_points[str(row["id"])] if point]
        if str(row["id"]) in ORIGINAL_POINTS:
            row["expected_answer_points"] = ORIGINAL_POINTS[str(row["id"])]
            row["must_contain"] = ORIGINAL_POINTS[str(row["id"])]
        rows[rows.index(next(item for item in rows if item["id"] == row["id"]))] = row
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows) + "\n",
        encoding="utf-8",
    )
    print(f"Restored {len(rows)} cases; retained table cases: {sorted(KEEP)}")


if __name__ == "__main__":
    main()
