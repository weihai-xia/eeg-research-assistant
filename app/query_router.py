"""Dependency-free query routing for single-hop and multi-hop retrieval."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class RouteDecision:
    mode: str
    confidence: float
    reasons: tuple[str, ...]


_MULTI_CUES = (
    "compare", "comparison", "contrast", "difference", "common", "jointly",
    "across", "between", "respectively", "\u5206\u522b", "\u6bd4\u8f83", "\u5bf9\u6bd4", "\u5171\u540c", "\u8054\u7cfb",
    "\u5dee\u5f02", "\u54ea\u4e9b\u65b9\u6cd5", "\u591a\u7bc7\u8bba\u6587", "\u7ed3\u5408",
)
_KNOWN_ENTITIES = (
    "heegnet", "latte", "hybra", "eeg-moce", "moce", "stgate", "conformer",
    "eegconformer", "spdim", "sahgnn", "hcfsln", "eisatc", "stanet",
    "core-sleep", "coresleep", "eeg-transformer", "global adaptive transformer",
)

ENTITY_ALIASES = {
    "heegnet": "heegnet",
    "latte": "latte",
    "hybra": "hybra",
    "eeg-moce": "moce",
    "moce": "moce",
    "stgate": "stgate",
    "conformer": "conformer",
    "eegconformer": "conformer",
    "spdim": "spdim",
    "sahgnn": "sahgnn",
    "hcfsln": "hcfsln",
    "eisatc": "eisatc",
    "stanet": "stanet",
    "core-sleep": "core-sleep",
    "coresleep": "core-sleep",
    "eeg-transformer": "eeg-transformer",
    "global adaptive transformer": "global adaptive transformer",
}


def _entity_count(question: str) -> int:
    return len(extract_entities(question))


def extract_entities(question: str) -> list[str]:
    """Return distinct known method entities mentioned in a question."""
    text = question.lower()
    found = [canonical for alias, canonical in ENTITY_ALIASES.items() if alias in text]
    return list(dict.fromkeys(found))


def decompose_query(question: str) -> list[tuple[str, str]]:
    """Create one focused subquery per recognized method entity."""
    entities = extract_entities(question)
    return [(entity, f"{entity} {question}") for entity in entities]


def route_query(question: str, *, forced_mode: str = "auto") -> RouteDecision:
    """Classify a query without an extra model call.

    ``single`` is the safe default. ``multi_hop`` is selected for explicit
    comparisons or multiple recognizable model/paper entities. The router is
    intentionally conservative so ordinary questions do not pay the multi-hop
    context cost.
    """
    if forced_mode not in {"auto", "single", "multi_hop"}:
        raise ValueError("retrieval_mode must be auto, single, or multi_hop")
    if forced_mode != "auto":
        return RouteDecision(forced_mode, 1.0, ("forced by request",))
    text = question.lower()
    cue_hits = tuple(cue for cue in _MULTI_CUES if cue in text)
    entities = _entity_count(question)
    if entities >= 2:
        return RouteDecision("multi_hop", 0.95, (f"recognized entities: {entities}",))
    if cue_hits and entities >= 1:
        return RouteDecision("multi_hop", 0.85, (f"comparison cues: {', '.join(cue_hits[:3])}",))
    if cue_hits:
        return RouteDecision("probe", 0.55, (f"ambiguous cue: {cue_hits[0]}",))
    return RouteDecision("single", 0.95, ("no multi-source cue",))


def likely_multi_source(question: str, document_count: int) -> bool:
    """Fallback promotion signal after a normal probe retrieval."""
    return document_count >= 3 and bool(
        re.search(
            r"compare|comparison|contrast|between|across|common|jointly|\u5206\u522b|\u6bd4\u8f83|\u5bf9\u6bd4|\u5171\u540c|\u5dee\u5f02|\u8054\u7cfb",
            question,
            re.IGNORECASE,
        )
    )
