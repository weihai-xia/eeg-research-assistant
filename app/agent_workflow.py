"""A bounded, inspectable workflow that routes questions to research tools."""

from dataclasses import dataclass, field
from typing import Any

from app.agent_tools import ResearchTools
from app.metadata import PaperMetadataStore
from app.paper_registry import resolve_requested_papers
from app.query_router import RouteDecision, likely_multi_source, route_query


@dataclass
class AgentRun:
    """Serializable trace returned by the constrained workflow."""

    question: str
    route: RouteDecision
    steps: list[str] = field(default_factory=list)
    metadata_candidates: list[dict[str, Any]] = field(default_factory=list)
    evidence: dict[str, Any] | None = None
    comparison: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "route": {
                "mode": self.route.mode,
                "confidence": self.route.confidence,
                "reasons": list(self.route.reasons),
            },
            "steps": list(self.steps),
            "metadata_candidates": self.metadata_candidates,
            "evidence": self.evidence,
            "comparison": self.comparison,
        }


class ConstrainedAgentWorkflow:
    """Route to a small fixed set of tools with no open-ended agent loop.

    The workflow intentionally returns evidence and a trace instead of an LLM
    answer. A later answer node can consume this state while retaining the
    explicit tool-call boundary and source coverage information.
    """

    def __init__(self, tools: ResearchTools, metadata: PaperMetadataStore) -> None:
        self.tools = tools
        self.metadata = metadata

    def _catalog(self) -> list[str]:
        return [record.document for record in self.metadata.all()]

    def _requested_documents(self, question: str) -> list[str]:
        catalog = self._catalog()
        return [item.document_name for item in resolve_requested_papers(question, catalog)]

    def run(
        self,
        question: str,
        *,
        limit: int | None = None,
        document_name: str | None = None,
        retrieval_mode: str = "auto",
    ) -> dict[str, Any]:
        """Execute at most one route and one bounded probe promotion."""
        if not question.strip():
            raise ValueError("question must not be empty")
        decision = route_query(question, forced_mode=retrieval_mode)
        trace = AgentRun(question=question, route=decision)
        effective_limit = limit or self.tools.default_limit

        if decision.mode == "probe" and document_name is None:
            trace.steps.append("search_papers: probe")
            probe = self.tools.retrieve_evidence(question, limit=effective_limit)
            trace.evidence = probe
            document_count = len({item["document"] for item in probe["evidence"]})
            if likely_multi_source(question, document_count):
                decision = RouteDecision(
                    "multi_hop",
                    0.70,
                    decision.reasons + ("probe promoted",),
                )
                trace.route = decision
            else:
                trace.route = RouteDecision(
                    "single",
                    0.60,
                    decision.reasons + ("probe stayed single",),
                )
                trace.steps.append("route complete")
                return trace.to_dict()

        if decision.mode in {"multi_hop", "multi_summary"} and document_name is None:
            requested = self._requested_documents(question)
            if len(requested) >= 2:
                trace.steps.append("compare_papers: fixed per-paper quota")
                trace.comparison = self.tools.compare_papers(
                    question,
                    requested,
                    limit_per_paper=max(1, effective_limit // len(requested)),
                )
                trace.evidence = None
                trace.steps.append("route complete")
                return trace.to_dict()

        trace.steps.append("search_paper_metadata: candidate context")
        trace.metadata_candidates = self.tools.search_paper_metadata(question, limit=10)
        trace.steps.append("retrieve_evidence: single source")
        trace.evidence = self.tools.retrieve_evidence(
            question,
            limit=effective_limit,
            document_name=document_name,
        )
        trace.steps.append("route complete")
        return trace.to_dict()


def build_workflow(*, tools: ResearchTools, metadata: PaperMetadataStore) -> ConstrainedAgentWorkflow:
    """Create the default bounded workflow for API or CLI integrations."""
    return ConstrainedAgentWorkflow(tools, metadata)
