"""Grounded question answering built on the validated Milestone 1 retriever."""

import re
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
_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_CLAIM_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "does", "for",
    "from", "has", "have", "in", "into", "is", "it", "of", "on", "or", "that",
    "the", "their", "this", "to", "uses", "using", "was", "were", "which", "with",
}


def answer_declines(answer: str) -> bool:
    """Detect an explicit model refusal so the API flag matches its answer text."""
    return bool(_INSUFFICIENT_RE.search(answer))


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
    groups: dict[str, list[SearchResult]] = {}
    for source in sources:
        groups.setdefault(source.document_name, []).append(source)
    blocks: list[str] = []
    index = 1
    for document, document_sources in groups.items():
        evidence = [f"=== SOURCE: {document} ==="]
        for source in document_sources:
            evidence.append(
                f"[Evidence {index}]\nDocument: {source.document_name}\n"
                f"Page: {source.page_number}\nChunk ID: {source.chunk_id}\nContent:\n{source.text}"
            )
            index += 1
        blocks.append("\n".join(evidence))
    return "\n\n".join(blocks)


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

    def ask(
        self,
        question: str,
        *,
        limit: int,
        document_name: str | None = None,
        retrieval_mode: str = "auto",
    ) -> RAGAnswer:
        decision = route_query(question, forced_mode=retrieval_mode)
        self.last_route = decision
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
        elif decision.mode == "multi_hop" and document_name is None:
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
        if not sources or sources[0].score < self.min_retrieval_score:
            return RAGAnswer(
                answer="The retrieved evidence is insufficient to answer this question.",
                sources=sources,
                insufficient_evidence=True,
            )

        store_catalog = getattr(self.store, "list_documents", list)()
        document_names = [str(item["document"]) for item in store_catalog if "document" in item]
        coverage_ok, missing_entities = _required_document_coverage(question, sources, document_names)
        if decision.mode == "multi_hop" and not coverage_ok:
            missing = ", ".join(missing_entities)
            return RAGAnswer(
                answer=f"The retrieved evidence is insufficient for all requested sources: {missing}.",
                sources=sources,
                insufficient_evidence=True,
            )

        context = format_grouped_evidence(sources) if decision.mode == "multi_hop" else format_evidence(sources)
        answer = self.provider.answer(question=question, context=context)
        if not validate_answer_citations(answer, sources):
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
