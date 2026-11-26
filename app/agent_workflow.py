"""A bounded, inspectable workflow that routes questions to research tools."""

import re
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agent_tools import ResearchTools
from app.metadata import PaperMetadataStore
from app.models import RAGAnswer, SearchResult
from app.paper_registry import resolve_requested_papers
from app.query_router import RouteDecision, likely_multi_source, route_query
from app.rag import (
    _citation_failures,
    _multi_hop_source_failures,
    _remap_local_evidence_labels,
    _repair_answer_once,
    _source_answer,
    _source_related_mechanism,
    _synthesize_multi_hop_answer,
    answer_declines,
    expand_evidence_ranges,
    format_evidence,
    format_grouped_evidence,
    validate_answer_citations,
)

_COMPARISON_HEADINGS = (
    "Question:",
    "Papers considered:",
    "Per-paper evidence:",
    "Shared findings:",
    "Key differences:",
    "Limitations / insufficient evidence:",
    "Sources:",
)


def _execute_with_trace(graph: Any, initial: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Capture node completions without sharing mutable trace state between requests."""
    state = dict(initial)
    events: list[dict[str, Any]] = []
    started = perf_counter()
    for update in graph.stream(initial, stream_mode="updates"):
        node, changes = next(iter(update.items()))
        state.update(changes or {})
        event: dict[str, Any] = {"node": node, "elapsed_ms": round((perf_counter() - started) * 1000, 2)}
        if node in {"route", "probe", "resolve_papers"} and "decision" in state:
            event["route"] = state["decision"].mode
        if node in {"compare_papers", "single_paper", "complete"} and "trace" in state:
            trace = state["trace"]
            if isinstance(trace, AgentRun):
                event["evidence_count"] = (
                    sum(len(paper.get("evidence", [])) for paper in trace.comparison["papers"])
                    if trace.comparison else len((trace.evidence or {}).get("evidence", []))
                )
        if node in {"validate", "repair"}:
            event["validation_failures"] = state.get("final_failures", [])
        if node == "finish":
            event["repair_attempted"] = state.get("repair_attempted", False)
        events.append(event)
        started = perf_counter()
    return state, events


def _comparison_template_failures(answer: str) -> list[str]:
    """Return missing required headings for a research comparison answer."""
    return [heading for heading in _COMPARISON_HEADINGS if heading not in answer]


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


class AnswerState(TypedDict, total=False):
    """State passed between the bounded LangGraph answer nodes."""

    question: str
    limit: int | None
    document_name: str | None
    retrieval_mode: str
    trace: dict[str, Any]
    sources: list[SearchResult]
    context: str
    route_mode: str
    draft: str
    initial_draft: str
    failures: list[str]
    final_failures: list[str]
    repair_attempted: bool
    repaired_draft: str | None
    unsupported_documents: list[str]
    limited_documents: list[str]
    fallback_retrieval_documents: list[str]
    payload: dict[str, Any]


class PlanState(TypedDict, total=False):
    question: str
    limit: int | None
    document_name: str | None
    retrieval_mode: str
    trace: AgentRun
    decision: RouteDecision
    effective_limit: int
    requested: list[str]
    probe_stayed_single: bool


class ConstrainedAgentWorkflow:
    """Route to a small fixed set of tools with no open-ended agent loop.

    The workflow intentionally returns evidence and a trace instead of an LLM
    answer. A later answer node can consume this state while retaining the
    explicit tool-call boundary and source coverage information.
    """

    def __init__(
        self,
        tools: ResearchTools,
        metadata: PaperMetadataStore,
        *,
        comparison_chunks_per_paper: int = 3,
        summary_chunks_per_paper: int = 2,
    ) -> None:
        self.tools = tools
        self.metadata = metadata
        self.comparison_chunks_per_paper = comparison_chunks_per_paper
        self.summary_chunks_per_paper = summary_chunks_per_paper
        builder = StateGraph(PlanState)
        for name, node in (
            ("route", self._route),
            ("probe", self._probe),
            ("resolve_papers", self._resolve_papers),
            ("compare_papers", self._compare),
            ("single_paper", self._single),
            ("complete", self._complete),
        ):
            builder.add_node(name, node)
        builder.add_edge(START, "route")
        builder.add_conditional_edges(
            "route", lambda state: "probe" if state["decision"].mode == "probe"
            and state.get("document_name") is None else "resolve_papers",
        )
        builder.add_conditional_edges(
            "probe", lambda state: "complete" if state["probe_stayed_single"]
            else "resolve_papers",
        )
        builder.add_conditional_edges(
            "resolve_papers", lambda state: "compare_papers"
            if state["decision"].mode in {"multi_hop", "multi_summary"}
            and state.get("document_name") is None and len(state["requested"]) >= 2
            else "single_paper",
        )
        builder.add_edge("compare_papers", "complete")
        builder.add_edge("single_paper", "complete")
        builder.add_edge("complete", END)
        self.graph = builder.compile()

    def _catalog(self) -> list[str]:
        metadata_names = [record.document for record in self.metadata.all()]
        store = getattr(self.tools, "store", None)
        indexed_names = []
        if store is not None:
            indexed_names = [
                str(item["document"])
                for item in store.list_documents()
                if "document" in item
            ]
        return list(dict.fromkeys((*metadata_names, *indexed_names)))

    def _requested_documents(self, question: str) -> list[str]:
        catalog = self._catalog()
        return [item.document_name for item in resolve_requested_papers(question, catalog)]

    def _route(self, state: PlanState) -> dict[str, Any]:
        decision = route_query(state["question"], forced_mode=state["retrieval_mode"])
        return {"decision": decision, "trace": AgentRun(state["question"], decision),
                "effective_limit": state.get("limit") or self.tools.default_limit}

    def _probe(self, state: PlanState) -> dict[str, Any]:
        trace = state["trace"]
        trace.steps.append("search_papers: probe")
        probe = self.tools.retrieve_evidence(state["question"], limit=state["effective_limit"])
        trace.evidence = probe
        decision = state["decision"]
        promoted = likely_multi_source(
            state["question"], len({item["document"] for item in probe["evidence"]})
        )
        trace.route = RouteDecision(
            "multi_hop" if promoted else "single",
            0.70 if promoted else 0.60,
            decision.reasons + (("probe promoted",) if promoted else ("probe stayed single",)),
        )
        if not promoted:
            trace.steps.append("route complete")
        return {"trace": trace, "decision": trace.route, "probe_stayed_single": not promoted}

    def _resolve_papers(self, state: PlanState) -> dict[str, Any]:
        decision = state["decision"]
        document_name = state.get("document_name")
        requested: list[str] = []
        if document_name is None and decision.mode in {"single", "multi_hop", "multi_summary"}:
            requested = self._requested_documents(state["question"])
            if decision.mode == "single" and len(requested) == 1:
                document_name = requested[0]
        return {"requested": requested, "document_name": document_name}

    def _compare(self, state: PlanState) -> dict[str, Any]:
        trace = state["trace"]
        requested = state["requested"]
        decision = state["decision"]
        configured_quota = (
            self.comparison_chunks_per_paper if decision.mode == "multi_hop"
            else self.summary_chunks_per_paper
        )
        trace.steps.append("compare_papers: fixed per-paper quota")
        trace.comparison = self.tools.compare_papers(
            state["question"], requested,
            limit_per_paper=min(configured_quota, max(1, state["effective_limit"] // len(requested))),
        )
        trace.evidence = None
        return {"trace": trace}

    def _single(self, state: PlanState) -> dict[str, Any]:
        trace = state["trace"]
        trace.steps.append("search_paper_metadata: candidate context")
        trace.metadata_candidates = self.tools.search_paper_metadata(state["question"], limit=10)
        trace.steps.append("retrieve_evidence: single source")
        trace.evidence = self.tools.retrieve_evidence(
            state["question"], limit=state["effective_limit"],
            document_name=state.get("document_name"),
        )
        return {"trace": trace}

    @staticmethod
    def _complete(state: PlanState) -> dict[str, Any]:
        trace = state["trace"]
        if not state.get("probe_stayed_single"):
            trace.steps.append("route complete")
        return {"trace": trace}

    def run(
        self, question: str, *, limit: int | None = None,
        document_name: str | None = None, retrieval_mode: str = "auto",
    ) -> dict[str, Any]:
        """Route and retrieve through a bounded LangGraph plan."""
        if not question.strip():
            raise ValueError("question must not be empty")
        state, events = _execute_with_trace(self.graph, {
            "question": question, "limit": limit,
            "document_name": document_name, "retrieval_mode": retrieval_mode,
        })
        return {**state["trace"].to_dict(), "graph_trace": events}


def build_workflow(
    *,
    tools: ResearchTools,
    metadata: PaperMetadataStore,
    comparison_chunks_per_paper: int = 3,
    summary_chunks_per_paper: int = 2,
) -> ConstrainedAgentWorkflow:
    """Create the default bounded workflow for API or CLI integrations."""
    return ConstrainedAgentWorkflow(
        tools,
        metadata,
        comparison_chunks_per_paper=comparison_chunks_per_paper,
        summary_chunks_per_paper=summary_chunks_per_paper,
    )


class AgentAnswerWorkflow:
    """Generate one grounded answer from a bounded workflow trace."""

    def __init__(
        self,
        workflow: ConstrainedAgentWorkflow,
        provider: Any,
        *,
        min_retrieval_score: float = 0.40,
    ) -> None:
        self.workflow = workflow
        self.provider = provider
        self.min_retrieval_score = min_retrieval_score
        builder = StateGraph(AnswerState)
        for name, node in (
            ("retrieve", self._retrieve),
            ("generate", self._generate),
            ("validate", self._validate),
            ("repair", self._repair),
            ("finish", self._finish),
        ):
            builder.add_node(name, node)
        builder.add_edge(START, "retrieve")
        builder.add_conditional_edges(
            "retrieve",
            lambda state: "finish" if state.get("payload") else "generate",
            {"finish": "finish", "generate": "generate"},
        )
        builder.add_edge("generate", "validate")
        builder.add_conditional_edges(
            "validate",
            lambda state: "repair" if state["failures"] else "finish",
            {"repair": "repair", "finish": "finish"},
        )
        builder.add_edge("repair", "finish")
        builder.add_edge("finish", END)
        self.graph = builder.compile()

    @staticmethod
    def _sources_from_trace(trace: dict[str, Any]) -> list[SearchResult]:
        evidence: list[dict[str, Any]] = []
        if trace.get("evidence"):
            evidence.extend(trace["evidence"].get("evidence", []))
        if trace.get("comparison"):
            for paper in trace["comparison"].get("papers", []):
                evidence.extend(paper.get("evidence", []))
        return [
            SearchResult(
                chunk_id=str(item["chunk_id"]),
                document_name=str(item["document"]),
                page_number=int(item["page"]),
                score=float(item["score"]),
                text=str(item["text"]),
                final_score=float(item["hybrid_score"]) if "hybrid_score" in item else None,
            )
            for item in evidence
        ]

    @staticmethod
    def _extractive_related_note(sources: list[SearchResult]) -> str | None:
        """Return one cited method sentence when the model declines a fallback."""
        keywords = (
            "attention",
            "architecture",
            "hyperbolic",
            "transformer",
            "encoder",
            "lora",
            "subject-specific",
            "cross-subject",
            "adaptation",
        )
        candidates: list[tuple[int, int, str]] = []
        for index, source in enumerate(sources, start=1):
            for sentence in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", source.text)):
                sentence = sentence.strip()
                if len(sentence) < 40:
                    continue
                score = sum(keyword in sentence.lower() for keyword in keywords)
                if score:
                    candidates.append((score, index, sentence))
        if not candidates:
            return None
        _, index, sentence = max(candidates, key=lambda item: (item[0], -item[1]))
        return f"- {sentence[:900]} [Evidence {index}]"

    def _generate_multi(
        self,
        question: str,
        sources: list[SearchResult],
        *,
        summary_only: bool,
    ) -> tuple[str, list[str], list[str], list[str]]:
        grouped: dict[str, list[SearchResult]] = {}
        for source in sources:
            grouped.setdefault(source.document_name, []).append(source)
        notes: list[str] = []
        unsupported_documents: list[str] = []
        limited_documents: list[str] = []
        fallback_retrieval_documents: list[str] = []
        index_by_document: dict[str, list[int]] = {}
        for index, source in enumerate(sources, start=1):
            index_by_document.setdefault(source.document_name, []).append(index)
        for document, document_sources in grouped.items():
            local_answer = _source_answer(
                self.provider,
                question=question,
                document=document,
                sources=document_sources,
            )
            local_answer = expand_evidence_ranges(local_answer)
            if answer_declines(local_answer) or not validate_answer_citations(local_answer, document_sources):
                fallback_query = (
                    f"{document} main method architecture mechanism contribution "
                    "hyperbolic attention cross-subject EEG classification"
                )
                fallback_bundle = self.workflow.tools.retrieve_evidence(
                    fallback_query,
                    limit=2,
                    document_name=document,
                )
                fallback_sources = self._sources_from_trace({"evidence": fallback_bundle})
                existing_ids = {source.chunk_id for source in sources}
                fallback_sources = [
                    source for source in fallback_sources if source.chunk_id not in existing_ids
                ]
                if fallback_sources:
                    fallback_retrieval_documents.append(document)
                    sources.extend(fallback_sources)
                    document_sources.extend(fallback_sources)
                    index_by_document[document].extend(
                        range(len(sources) - len(fallback_sources) + 1, len(sources) + 1)
                    )
                related_answer = _source_related_mechanism(
                    self.provider,
                    question=question,
                    document=document,
                    sources=document_sources,
                )
                related_answer = expand_evidence_ranges(related_answer)
                if answer_declines(related_answer) or not validate_answer_citations(
                    related_answer, document_sources
                ):
                    related_answer = self._extractive_related_note(document_sources)
                    if related_answer is None:
                        unsupported_documents.append(document)
                        notes.append(f"- Evidence is insufficient for {document} on the requested aspect.")
                        continue
                limited_documents.append(document)
                note = _remap_local_evidence_labels(
                    related_answer,
                    index_by_document[document],
                )
                notes.append(note)
                continue
            note = _remap_local_evidence_labels(local_answer, index_by_document[document])
            if note.lower().startswith("source:"):
                note = note.split("\n", maxsplit=1)[-1]
            notes.append(note)
        source_notes = "\n\n".join(notes)
        if summary_only:
            return (
                f"Per-paper evidence:\n{source_notes}",
                unsupported_documents,
                limited_documents,
                fallback_retrieval_documents,
            )
        if limited_documents:
            documents = " and ".join(limited_documents)
            answer = (
                f"Question:\n{question}\n\n"
                "Papers considered:\n"
                + "\n".join(f"- {document}" for document in grouped)
                + f"\n\nPer-paper evidence:\n{source_notes}\n\n"
                "Shared findings:\n- None established from the evidence.\n\n"
                "Key differences:\n"
                "- Comparison limitation: direct evidence for the requested comparison dimension is unavailable "
                f"for {documents}.\n\n"
                "Limitations / insufficient evidence:\n"
                "- Comparison limitation: direct evidence for the requested comparison dimension is unavailable "
                f"for {documents}.\n\n"
                "Sources:\n"
                + " ".join(f"[Evidence {index}]" for index in range(1, len(sources) + 1))
            )
            return answer, unsupported_documents, limited_documents, fallback_retrieval_documents
        return (
            _synthesize_multi_hop_answer(
                self.provider,
                question=question,
                source_notes=source_notes,
            ),
            unsupported_documents,
            limited_documents,
            fallback_retrieval_documents,
        )

    @staticmethod
    def _validation_failures(
        answer: str,
        sources: list[SearchResult],
        *,
        route_mode: str,
    ) -> list[str]:
        """Collect deterministic reasons for withholding or repairing an answer."""
        failures = _citation_failures(answer, sources)
        if route_mode == "multi_hop":
            failures.extend(_multi_hop_source_failures(answer, sources))
            failures.extend(
                f"missing comparison heading: {heading}"
                for heading in _comparison_template_failures(answer)
            )
        return failures

    def _retrieve(self, state: AnswerState) -> dict[str, Any]:
        question = state["question"]
        trace = self.workflow.run(
            question,
            limit=state.get("limit"),
            document_name=state.get("document_name"),
            retrieval_mode=state["retrieval_mode"],
        )
        sources = self._sources_from_trace(trace)
        route_mode = str(trace["route"]["mode"])
        comparison = trace.get("comparison") or {}
        if comparison.get("missing_documents"):
            result = RAGAnswer(
                answer=(
                    "The retrieved evidence is insufficient for all requested sources: "
                    + ", ".join(str(item) for item in comparison["missing_documents"])
                    + "."
                ),
                sources=sources,
                insufficient_evidence=True,
            )
            return {
                "trace": trace,
                "sources": sources,
                "payload": self._result_payload(
                    trace, result, repair_attempted=False, citation_validated=True
                ),
            }
        if not sources or max(source.relevance_score for source in sources) < self.min_retrieval_score:
            result = RAGAnswer(
                answer="The retrieved evidence is insufficient to answer this question.",
                sources=sources,
                insufficient_evidence=True,
            )
            return {
                "trace": trace,
                "sources": sources,
                "payload": self._result_payload(
                    trace, result, repair_attempted=False, citation_validated=True
                ),
            }
        return {"trace": trace, "sources": sources, "route_mode": route_mode}

    def _generate(self, state: AnswerState) -> dict[str, Any]:
        question = state["question"]
        sources = state["sources"]
        route_mode = state["route_mode"]
        context = format_grouped_evidence(sources) if route_mode == "multi_hop" else format_evidence(sources)
        unsupported_documents: list[str] = []
        limited_documents: list[str] = []
        fallback_retrieval_documents: list[str] = []
        if route_mode in {"multi_hop", "multi_summary"}:
            draft, unsupported_documents, limited_documents, fallback_retrieval_documents = (
                self._generate_multi(
                    question,
                    sources,
                    summary_only=route_mode == "multi_summary",
                )
            )
            context = format_grouped_evidence(sources) if route_mode == "multi_hop" else format_evidence(sources)
        else:
            draft = self.provider.answer(question=question, context=context)
        draft = expand_evidence_ranges(draft)
        return {
            "sources": sources,
            "context": context,
            "draft": draft,
            "initial_draft": draft,
            "unsupported_documents": unsupported_documents,
            "limited_documents": limited_documents,
            "fallback_retrieval_documents": fallback_retrieval_documents,
        }

    def _validate(self, state: AnswerState) -> dict[str, Any]:
        draft = state["draft"]
        sources = state["sources"]
        route_mode = state["route_mode"]
        failures = self._validation_failures(draft, sources, route_mode=route_mode)
        return {"failures": failures, "final_failures": failures, "repair_attempted": bool(failures)}

    def _repair(self, state: AnswerState) -> dict[str, Any]:
        draft = expand_evidence_ranges(
            _repair_answer_once(
                self.provider,
                question=state["question"],
                context=state["context"],
                draft=state["draft"],
                failures=state["failures"],
            )
        )
        final_failures = self._validation_failures(
            draft, state["sources"], route_mode=state["route_mode"]
        )
        return {"draft": draft, "repaired_draft": draft, "final_failures": final_failures}

    def _finish(self, state: AnswerState) -> dict[str, Any]:
        if "payload" in state:
            return {}
        trace = state["trace"]
        sources = state["sources"]
        final_failures = state["final_failures"]
        valid = not final_failures
        if not valid:
            result = RAGAnswer(
                answer=(
                    "The generated answer did not contain valid references to the "
                    "retrieved evidence, so it was withheld. Please retry the question."
                ),
                sources=sources,
                insufficient_evidence=True,
            )
        else:
            result = RAGAnswer(
                answer=state["draft"],
                sources=sources,
                insufficient_evidence=False,
            )
        payload = self._result_payload(
            trace,
            result,
            repair_attempted=state["repair_attempted"],
            citation_validated=valid,
            partial_evidence=bool(state["unsupported_documents"]),
            unsupported_documents=state["unsupported_documents"],
            limited_documents=state["limited_documents"],
            generation_trace={
                "initial_draft": state["initial_draft"],
                "initial_validation_failures": state["failures"],
                "repaired_draft": state.get("repaired_draft"),
                "final_validation_failures": final_failures,
                "fallback_retrieval_documents": state["fallback_retrieval_documents"],
            },
        )
        return {"payload": payload}

    def answer(
        self,
        question: str,
        *,
        limit: int | None = None,
        document_name: str | None = None,
        retrieval_mode: str = "auto",
    ) -> dict[str, Any]:
        """Run the bounded retrieval, generation, validation and repair graph."""
        state, events = _execute_with_trace(
            self.graph,
            {
                "question": question,
                "limit": limit,
                "document_name": document_name,
                "retrieval_mode": retrieval_mode,
            },
        )
        return {**state["payload"], "graph_trace": state["trace"]["graph_trace"] + events}

    @staticmethod
    def _result_payload(
        trace: dict[str, Any],
        result: RAGAnswer,
        *,
        repair_attempted: bool,
        citation_validated: bool,
        partial_evidence: bool = False,
        unsupported_documents: list[str] | None = None,
        limited_documents: list[str] | None = None,
        generation_trace: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "answer": result.answer,
            "sources": [
                {
                    "document": source.document_name,
                    "page": source.page_number,
                    "chunk_id": source.chunk_id,
                    "score": source.score,
                }
                for source in result.sources
            ],
            "insufficient_evidence": result.insufficient_evidence,
            "citation_validated": citation_validated,
            "partial_evidence": partial_evidence,
            "unsupported_documents": unsupported_documents or [],
            "limited_documents": limited_documents or [],
            "route": trace["route"],
            "steps": trace["steps"],
            "repair_attempted": repair_attempted,
            "generation_trace": generation_trace,
        }
