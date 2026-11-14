"""Primary-versus-experimental case selection for evaluation."""

from collections.abc import Iterable

PRIMARY_TWO_PAPER_IDS = frozenset(
    {
        "compare_hyperbolic_methods",
        "compare_domain_adaptation",
        "compare_heegnet_moce_hyperbolic",
        "compare_latte_conformer_attention",
        "compare_hybra_conformer_ablation",
    }
)


def is_table_or_numeric_case(case: dict[str, object]) -> bool:
    """Identify cases derived from tables or exact numerical claims."""
    case_id = str(case["id"])
    question = str(case["question"])
    return case_id.startswith(("table_", "numeric_", "compare_table_", "compare_numeric_")) or "Table " in question


def is_primary_case(case: dict[str, object]) -> bool:
    """Keep single-paper concepts and a curated set of two-paper comparisons."""
    if is_table_or_numeric_case(case):
        return False
    documents = case.get("expected_documents", [])
    if not isinstance(documents, list):
        return False
    if len(documents) == 1:
        return True
    return str(case["id"]) in PRIMARY_TWO_PAPER_IDS


def select_primary_cases(cases: Iterable[dict[str, object]]) -> list[dict[str, object]]:
    """Return the reliable primary benchmark subset without mutating input."""
    return [case for case in cases if is_primary_case(case)]
