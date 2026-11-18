from app.agent_workflow import AgentAnswerWorkflow
from scripts.evaluate_agent import evaluate_case
from tests.test_agent_workflow import FakeProvider, make_workflow


def test_agent_evaluator_checks_route_tools_and_scope() -> None:
    workflow = make_workflow()
    case = {
        "id": "single",
        "question": "What is domain alignment?",
        "expected_route": "single",
        "expected_tools": ["search_paper_metadata", "retrieve_evidence"],
        "allowed_documents": ["heegnet.pdf"],
        "expected_insufficient_evidence": False,
    }
    result = evaluate_case(
        case,
        workflow=workflow,
        answer_workflow=AgentAnswerWorkflow(
            workflow,
            FakeProvider("HEEGNet uses domain alignment [Evidence 1]."),
            min_retrieval_score=0.4,
        ),
        plan_only=False,
        max_steps=4,
    )

    assert result["passed"] is True
    assert result["loop_safe"] is True
    assert result["citation_support_ok"] is True


def test_agent_evaluator_can_run_without_ollama() -> None:
    workflow = make_workflow()
    case = {
        "id": "plan-only",
        "question": "What is domain alignment?",
        "expected_route": "single",
        "expected_tools": ["retrieve_evidence"],
        "allowed_documents": ["heegnet.pdf"],
    }
    result = evaluate_case(
        case,
        workflow=workflow,
        answer_workflow=None,
        plan_only=True,
        max_steps=4,
    )

    assert result["passed"] is True
    assert result["refusal_ok"] is None
    assert result["citation_support_ok"] is None
