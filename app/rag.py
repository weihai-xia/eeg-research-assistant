"""Grounded question answering built on the validated Milestone 1 retriever."""

import re
import time
from typing import Protocol

from app.embeddings import LocalEmbedder
from app.models import RAGAnswer, SearchResult
from app.paper_registry import extract_entities, resolve_requested_papers
from app.query_router import RouteDecision, likely_multi_source, route_query
from app.retrieval import search, search_multi_hop
from app.vector_store import QdrantVectorStore


class AnswerProvider(Protocol):
    def answer(self, *, question: str, context: str) -> str: ...


_INSUFFICIENT_RE = re.compile(
    r"\b(?:evidence|information|context)\s+(?:is\s+)?(?:currently\s+)?"
    r"insufficient\b|cannot\s+(?:determine|answer|be\s+determined)",
    re.IGNORECASE,
)
_EVIDENCE_LABEL_RE = re.compile(r"\[Evidence\s+(\d+)\]", re.IGNORECASE)
_EVIDENCE_RANGE_RE = re.compile(r"\[Evidence\s+(\d+)\s*[-–—]\s*(\d+)\]", re.IGNORECASE)
_EVIDENCE_PLACEHOLDER_RE = re.compile(r"\s*\[Evidence\s+[A-Za-z]+\]", re.IGNORECASE)
_CORRECTED_ANSWER_RE = re.compile(r"(?:^|\n)Corrected Answer:\s*", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_CLAIM_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "does", "for",
    "from", "has", "have", "in", "into", "is", "it", "of", "on", "or", "that",
    "the", "their", "this", "to", "uses", "using", "was", "were", "which", "with",
}
_COMPARISON_HEADING_PREFIXES = (
    "question:",
    "papers considered:",
    "per-paper evidence:",
    "shared findings:",
    "key differences:",
    "limitations / insufficient evidence:",
    "sources:",
)
_NON_CLAIM_PREFIXES = (
    "none established from the evidence",
    "none identified",
    "evidence is insufficient",
    "comparison limitation:",
)


def answer_declines(answer: str) -> bool:
    """Detect a whole-answer refusal, not a local multi-source limitation."""
    first_content = next((line.strip() for line in answer.splitlines() if line.strip()), "")
    return bool(_INSUFFICIENT_RE.search(first_content))


def expand_evidence_ranges(answer: str) -> str:
    """Expand a model-written Evidence range into individual valid labels."""
    def replacement(match: re.Match[str]) -> str:
        start, end = (int(match.group(1)), int(match.group(2)))
        if end < start or end - start > 9:
            return match.group(0)
        return " ".join(f"[Evidence {index}]" for index in range(start, end + 1))

    return _EVIDENCE_RANGE_RE.sub(replacement, answer)


def _claim_terms(text: str) -> set[str]:
    """Extract normalized content terms for the lightweight support check."""
    terms = set()
    for token in _TOKEN_RE.findall(text.lower()):
        if token in _CLAIM_STOPWORDS or len(token) < 4:
            continue
        # A small stem-like normalization handles common paraphrases such as
        # ``normalizes``/``normalization`` without adding an NLP dependency.
        terms.add(token[:7])
    return terms


def _remove_comparison_scaffolding(answer: str) -> str:
    """Keep comparison claims while ignoring structural headings and paper lists."""
    headings = {prefix[:-1] for prefix in _COMPARISON_HEADING_PREFIXES}
    output: list[str] = []
    skipped_list = False
    for line in answer.splitlines():
        stripped = line.strip()
        lowered = stripped.lower().rstrip(":")
        if lowered in headings:
            skipped_list = lowered in {"papers considered", "sources"}
            continue
        if skipped_list and stripped.startswith("-"):
            continue
        skipped_list = False
        output.append(line)
    return "\n".join(output)


def citation_support_details(answer: str, sources: list[SearchResult]) -> tuple[bool, list[str]]:
    """Check that cited claims have lexical support in their cited chunks.

    This is intentionally conservative and deterministic rather than a second
    LLM judge. It catches fabricated numbers, methods, and claims that merely
    attach a valid-looking Evidence label to unrelated text.
    """
    labels = [int(value) for value in _EVIDENCE_LABEL_RE.findall(answer)]
    if not labels or any(label < 1 or label > len(sources) for label in labels):
        return False, ["missing or out-of-range Evidence label"]

    failures: list[str] = []
    # Models commonly put one citation at the end of a short paragraph that
    # contains two sentences. Treat paragraph-level citations as covering the
    # paragraph, while still checking each sentence's terms independently.
    answer = _remove_comparison_scaffolding(answer)
    blocks = [part.strip() for part in re.split(r"\n\s*\n", answer) if part.strip()]
    paragraphs: list[str] = []
    pending: list[str] = []
    for block in blocks:
        pending.append(block)
        if _EVIDENCE_LABEL_RE.search(block):
            paragraphs.append("\n".join(pending))
            pending = []
    paragraphs.extend(pending)
    for paragraph in paragraphs:
        paragraph = re.sub(r"\s*\n\s*", " ", paragraph)
        paragraph_labels = [int(value) for value in _EVIDENCE_LABEL_RE.findall(paragraph)]
        sentences = [
            part.strip()
            for part in re.split(r"(?<=[.!?])\s+", paragraph)
            if part.strip()
        ]
        for sentence in sentences:
            structural = sentence.lstrip("- ").strip().lower()
            if any(structural.startswith(prefix) for prefix in _COMPARISON_HEADING_PREFIXES):
                continue
            if any(structural.startswith(prefix) for prefix in _NON_CLAIM_PREFIXES):
                continue
            sentence_labels = [int(value) for value in _EVIDENCE_LABEL_RE.findall(sentence)]
            labels_for_claim = sentence_labels or paragraph_labels
            claim = _EVIDENCE_LABEL_RE.sub("", sentence)
            terms = _claim_terms(claim)
            if not terms:
                continue
            if not labels_for_claim:
                failures.append(f"uncited claim: {claim[:80]}")
                continue
            cited_terms = set()
            for label in labels_for_claim:
                cited_terms.update(_claim_terms(sources[label - 1].text))
            overlap = terms & cited_terms
            # Short claims need one distinctive term; longer claims need at
            # least 20% lexical support to avoid unrelated citations.
            minimum = 1 if len(terms) <= 4 else max(2, round(len(terms) * 0.20))
            if len(overlap) < minimum:
                failures.append(
                    f"unsupported claim: {claim[:80]} (overlap {len(overlap)}/{len(terms)})"
                )
    return not failures, failures


def validate_answer_citations(
    answer: str,
    evidence_count: int | list[SearchResult],
) -> bool:
    """Ensure substantive claims cite and are supported by retrieved chunks.

    A refusal is valid without a citation because it explicitly reports that the
    retrieved context cannot support an answer. Every other answer must contain
    at least one ``[Evidence N]`` label, and every label must be in range.
    """
    if answer_declines(answer):
        return True
    if isinstance(evidence_count, int):
        labels = [int(value) for value in _EVIDENCE_LABEL_RE.findall(answer)]
        return bool(labels) and all(1 <= label <= evidence_count for label in labels)
    supported, _ = citation_support_details(answer, evidence_count)
    return supported


def format_evidence(sources: list[SearchResult]) -> str:
    """Make retrieved chunks legible to the LLM without delegating citations to it."""
    return "\n\n".join(
        f"[Evidence {index}]\n"
        f"Document: {source.document_name}\n"
        f"Page: {source.page_number}\n"
        f"Chunk ID: {source.chunk_id}\n"
        f"Content:\n{source.text}"
        for index, source in enumerate(sources, start=1)
    )


def format_grouped_evidence(sources: list[SearchResult]) -> str:
    """Format multi-hop context with explicit document boundaries."""
    # Preserve the source-list Evidence numbering even when grouping changes
    # display order. Citation validation uses positions in ``sources``.
    groups: dict[str, list[tuple[int, SearchResult]]] = {}
    for index, source in enumerate(sources, start=1):
        groups.setdefault(source.document_name, []).append((index, source))
    blocks: list[str] = []
    for document, document_sources in groups.items():
        evidence = [f"=== SOURCE: {document} ==="]
        for index, source in document_sources:
            evidence.append(
                f"[Evidence {index}]\nDocument: {source.document_name}\n"
                f"Page: {source.page_number}\nChunk ID: {source.chunk_id}\nContent:\n{source.text}"
            )
        blocks.append("\n".join(evidence))
    return "\n\n".join(blocks)


def _evidence_indices_by_document(sources: list[SearchResult]) -> dict[str, list[int]]:
    indices: dict[str, list[int]] = {}
    for index, source in enumerate(sources, start=1):
        indices.setdefault(source.document_name, []).append(index)
    return indices


def _remap_local_evidence_labels(answer: str, global_indices: list[int]) -> str:
    """Map a source-only Evidence 1..N answer to its global labels."""
    def replacement(match: re.Match[str]) -> str:
        local_index = int(match.group(1))
        if 1 <= local_index <= len(global_indices):
            return f"[Evidence {global_indices[local_index - 1]}]"
        return match.group(0)

    return _EVIDENCE_LABEL_RE.sub(replacement, answer)


def _citation_failures(answer: str, sources: list[SearchResult]) -> list[str]:
    """Return actionable validation feedback for one bounded repair retry."""
    if answer_declines(answer):
        return []
    supported, failures = citation_support_details(answer, sources)
    return [] if supported else failures


def _multi_hop_source_failures(answer: str, sources: list[SearchResult]) -> list[str]:
    """Ensure a non-refusal multi-paper answer cites every retrieved source."""
    if answer_declines(answer):
        return []
    labels = {int(value) for value in _EVIDENCE_LABEL_RE.findall(answer)}
    cited_documents = {
        source.document_name
        for index, source in enumerate(sources, start=1)
        if index in labels
    }
    required_documents = list(dict.fromkeys(source.document_name for source in sources))
    return [
        f"missing cited evidence from required source: {document}"
        for document in required_documents
        if document not in cited_documents
    ]


def _source_answer(
    provider: AnswerProvider,
    *,
    question: str,
    document: str,
    sources: list[SearchResult],
) -> str:
    """Ask for one paper's evidence-backed note, with a generic fallback."""
    context = format_evidence(sources)
    method = getattr(provider, "answer_source", None)
    if callable(method):
        return method(question=question, document=document, context=context)
    return provider.answer(
        question=(
            f"For {document} only, give at most two directly supported findings "
            f"relevant to this question, with Evidence labels: {question}"
        ),
        context=context,
    )


def _source_related_mechanism(
    provider: AnswerProvider,
    *,
    question: str,
    document: str,
    sources: list[SearchResult],
) -> str:
    """Extract one cited method detail when a comparison dimension is absent."""
    context = format_evidence(sources)
    method = getattr(provider, "answer_related_mechanism", None)
    if callable(method):
        return method(question=question, document=document, context=context)
    return provider.answer(
        question=(
            f"For {document} only, the requested comparison dimension may be unavailable. "
            "State one directly supported related method or mechanism with an Evidence label: "
            f"{question}"
        ),
        context=context,
    )


def _synthesize_multi_hop_answer(
    provider: AnswerProvider,
    *,
    question: str,
    source_notes: str,
) -> str:
    """Synthesize validated per-paper notes using a stable answer shape."""
    method = getattr(provider, "synthesize_multi_hop", None)
    if callable(method):
        return method(question=question, source_notes=source_notes)
    return provider.answer(
        question=(
            f"Answer this multi-paper question using the notes only: {question}\n"
            "Use headings Sources: and Comparison:, and preserve all Evidence labels."
        ),
        context=source_notes,
    )


def _repair_answer_once(
    provider: AnswerProvider,
    *,
    question: str,
    context: str,
    draft: str,
    failures: list[str],
) -> str:
    """Perform at most one evidence-constrained retry after citation failure."""
    method = getattr(provider, "repair_answer", None)
    if callable(method):
        repaired = method(question=question, context=context, draft=draft, failures=failures)
    else:
        repaired = provider.answer(
            question=(
                f"Rewrite the draft below using only supported claims and valid Evidence labels. "
                f"Question: {question}\nDraft: {draft}\nValidation failures: {'; '.join(failures)}"
            ),
            context=context,
        )
    marker = _CORRECTED_ANSWER_RE.search(repaired)
    return repaired[marker.end():].strip() if marker else repaired


def _required_document_coverage(
    question: str,
    sources: list[SearchResult],
    document_names: list[str],
) -> tuple[bool, list[str]]:
    """Check that each explicitly named method has a matching source document."""
    required = resolve_requested_papers(question, document_names)
    # If a named paper has not been indexed, it is intentionally treated as
    # missing evidence rather than silently disappearing from the requirement.
    required_keys = extract_entities(question)
    if len(required_keys) < 2:
        return True, required_keys
    resolved_keys = {paper.key for paper in required}
    source_names = {source.document_name for source in sources}
    covered = [paper for paper in required if paper.document_name in source_names]
    missing = [key for key in required_keys if key not in resolved_keys]
    missing.extend(paper.key for paper in required if paper not in covered)
    return not missing, missing


class RAGService:
    def __init__(
        self,
        *,
        embedder: LocalEmbedder,
        store: QdrantVectorStore,
        provider: AnswerProvider,
        min_retrieval_score: float,
        lexical_weight: float = 0.5,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.provider = provider
        self.min_retrieval_score = min_retrieval_score
        self.lexical_weight = lexical_weight
        self.last_route = RouteDecision("single", 1.0, ("not queried",))
        self.last_timings: dict[str, float] = {"retrieval_ms": 0.0}

    def _answer_multi_hop(
        self,
        question: str,
        sources: list[SearchResult],
        *,
        summary_only: bool = False,
    ) -> str:
        """Extract per-paper findings, optionally followed by a comparison."""
        evidence_indices = _evidence_indices_by_document(sources)
        grouped_sources: dict[str, list[SearchResult]] = {}
        for source in sources:
            grouped_sources.setdefault(source.document_name, []).append(source)

        notes: list[str] = []
        for document, document_sources in grouped_sources.items():
            local_answer = _source_answer(
                self.provider,
                question=question,
                document=document,
                sources=document_sources,
            )
            if answer_declines(local_answer):
                notes.append(f"Source: {document}\n- Evidence is insufficient for the requested aspect.")
                continue
            if not validate_answer_citations(local_answer, document_sources):
                notes.append(f"Source: {document}\n- Evidence is insufficient for the requested aspect.")
                continue
            notes.append(_remap_local_evidence_labels(local_answer, evidence_indices[document]))

        source_notes = "\n\n".join(notes)
        if summary_only:
            return f"Sources:\n{source_notes}"
        return _synthesize_multi_hop_answer(
            self.provider,
            question=question,
            source_notes=source_notes,
        )

    def ask(
        self,
        question: str,
        *,
        limit: int,
        document_name: str | None = None,
        retrieval_mode: str = "auto",
    ) -> RAGAnswer:
        retrieval_start = time.perf_counter()
        self.last_timings = {"retrieval_ms": 0.0}
        decision = route_query(question, forced_mode=retrieval_mode)
        self.last_route = decision
        if decision.mode == "single" and document_name is None:
            catalog = getattr(self.store, "list_documents", list)()
            names = [str(item["document"]) for item in catalog if "document" in item]
            resolved = resolve_requested_papers(question, names)
            if len(resolved) == 1:
                document_name = resolved[0].document_name
        if decision.mode == "probe" and document_name is None:
            probe_sources = search(
                question,
                embedder=self.embedder,
                store=self.store,
                limit=limit,
                lexical_weight=self.lexical_weight,
            )
            if likely_multi_source(question, len({item.document_name for item in probe_sources})):
                decision = RouteDecision("multi_hop", 0.70, decision.reasons + ("probe promoted",))
                self.last_route = decision
                sources = search_multi_hop(
                    question,
                    embedder=self.embedder,
                    store=self.store,
                    limit=limit,
                    lexical_weight=self.lexical_weight,
                )
            else:
                decision = RouteDecision("single", 0.60, decision.reasons + ("probe stayed single",))
                self.last_route = decision
                sources = probe_sources
        elif decision.mode in {"multi_hop", "multi_summary"} and document_name is None:
            sources = search_multi_hop(
                question,
                embedder=self.embedder,
                store=self.store,
                limit=limit,
                lexical_weight=self.lexical_weight,
            )
        else:
            sources = search(
                question,
                embedder=self.embedder,
                store=self.store,
                limit=limit,
                document_name=document_name,
                lexical_weight=self.lexical_weight,
            )
        self.last_timings["retrieval_ms"] = (time.perf_counter() - retrieval_start) * 1000
        if not sources or sources[0].relevance_score < self.min_retrieval_score:
            return RAGAnswer(
                answer="The retrieved evidence is insufficient to answer this question.",
                sources=sources,
                insufficient_evidence=True,
            )

        store_catalog = getattr(self.store, "list_documents", list)()
        document_names = [str(item["document"]) for item in store_catalog if "document" in item]
        coverage_ok, missing_entities = _required_document_coverage(question, sources, document_names)
        if decision.mode in {"multi_hop", "multi_summary"} and not coverage_ok:
            missing = ", ".join(missing_entities)
            return RAGAnswer(
                answer=f"The retrieved evidence is insufficient for all requested sources: {missing}.",
                sources=sources,
                insufficient_evidence=True,
            )

        context = format_grouped_evidence(sources) if decision.mode == "multi_hop" else format_evidence(sources)
        if decision.mode == "multi_summary":
            answer = self._answer_multi_hop(question, sources, summary_only=True)
        elif decision.mode == "multi_hop":
            answer = self._answer_multi_hop(question, sources)
        else:
            answer = self.provider.answer(question=question, context=context)
        answer = expand_evidence_ranges(answer)
        # A refusal is allowed without citations. Remove model placeholder
        # labels so an honest refusal never presents fake-looking references.
        if answer_declines(answer):
            answer = _EVIDENCE_PLACEHOLDER_RE.sub("", answer)
        failures = _citation_failures(answer, sources)
        if decision.mode in {"multi_hop", "multi_summary"}:
            failures.extend(_multi_hop_source_failures(answer, sources))
        if failures:
            answer = _repair_answer_once(
                self.provider,
                question=question,
                context=context,
                draft=answer,
                failures=failures,
            )
            answer = expand_evidence_ranges(answer)
        validation_ok = validate_answer_citations(answer, sources)
        if decision.mode in {"multi_hop", "multi_summary"}:
            validation_ok = validation_ok and not _multi_hop_source_failures(answer, sources)
        if not validation_ok:
            return RAGAnswer(
                answer=(
                    "The generated answer did not contain valid references to the "
                    "retrieved evidence, so it was withheld. Please retry the question."
                ),
                sources=sources,
                insufficient_evidence=True,
            )
        return RAGAnswer(
            answer=answer,
            sources=sources,
            insufficient_evidence=answer_declines(answer),
        )
