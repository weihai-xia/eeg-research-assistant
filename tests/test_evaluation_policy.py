from app.evaluation_policy import PRIMARY_TWO_PAPER_IDS, is_primary_case, select_primary_cases


def case(case_id: str, documents: list[str], question: str = "Question") -> dict[str, object]:
    return {"id": case_id, "question": question, "expected_documents": documents}


def test_primary_policy_keeps_single_paper_concepts() -> None:
    assert is_primary_case(case("concept", ["paper.pdf"]))


def test_primary_policy_excludes_table_and_numeric_cases() -> None:
    assert not is_primary_case(case("table_method", ["paper.pdf"]))
    assert not is_primary_case(case("numeric_result", ["paper.pdf"]))
    assert not is_primary_case(case("concept", ["paper.pdf"], "What does Table 2 report?"))


def test_primary_policy_only_keeps_curated_two_paper_cases() -> None:
    kept = case(next(iter(PRIMARY_TWO_PAPER_IDS)), ["a.pdf", "b.pdf"])
    excluded = case("weak_comparison", ["a.pdf", "b.pdf"])

    assert is_primary_case(kept)
    assert not is_primary_case(excluded)
    assert select_primary_cases([kept, excluded]) == [kept]
