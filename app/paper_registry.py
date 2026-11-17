"""Canonical paper identities used by query routing and multi-hop retrieval.

The index stores filenames, while users normally refer to a paper by a method
name.  Keeping that resolution in one place prevents the router, retriever,
and source-coverage check from drifting apart.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PaperSpec:
    key: str
    aliases: tuple[str, ...]
    filename_patterns: tuple[str, ...]
    retrieval_terms: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResolvedPaper:
    key: str
    document_name: str


PAPER_REGISTRY: tuple[PaperSpec, ...] = (
    PaperSpec("heegnet", ("heegnet",), ("heegnet",), ("hyperbolic", "hierarchical", "domain alignment", "moment alignment")),
    PaperSpec("latte", ("latte",), ("latte-hyperbolic",), ("Lorentz attention", "hyperbolic", "temporal", "baseline task")),
    PaperSpec("hybra", ("hybra",), ("hybra-eeg",), ("global local", "brain region", "channel region matching", "hyperbolic")),
    PaperSpec("moce", ("eeg-moce", "moce"), ("eeg-based-multimodal-learning-via-hyperbolic-mixture",), ("multimodal", "modality-specific", "learnable curvature", "fusion")),
    PaperSpec("stgate", ("stgate",), ("stgate-spatial-temporal",)),
    PaperSpec("conformer", ("eegconformer", "eeg conformer", "conformer"), ("eeg_conformer_", "eeg-conformer-"), ("self-attention", "convolution", "local global", "temporal")),
    PaperSpec("spdim", ("spdim",), ("spdim-source-free",)),
    PaperSpec("sahgnn", ("sa-hgnn", "sahgnn"), ("sa-hgnn",)),
    PaperSpec("hcfsln", ("hcfsln",), ("hcfsln",), ("adaptive hyperbolic few-shot", "multimodal", "anxiety detection")),
    PaperSpec("foundation", ("eeg foundation model", "foundation model"), ("test-time-adaptation-for-eeg-foundation",)),
    PaperSpec("riemannian", ("riemannian geometry", "riemannian"), ("riemannian-geometry-based-eeg-approaches",)),
    PaperSpec("eisatc", ("eisatc",), ("eisatc-",)),
    PaperSpec("stanet", ("stanet",), ("stanet-",)),
    PaperSpec("core-sleep", ("core-sleep", "coresleep"), ("core-sleep-",)),
    PaperSpec("eeg-transformer", ("eeg-transformer", "eeg transformer"), ("eeg-transformer-self-attention",)),
    PaperSpec("global-adaptive-transformer", ("global adaptive transformer",), ("global-adaptive-transformer",)),
)


def extract_entities(question: str) -> list[str]:
    """Return canonical paper keys explicitly named in a question."""
    text = question.lower()
    found = [spec.key for spec in PAPER_REGISTRY if any(alias in text for alias in spec.aliases)]
    return list(dict.fromkeys(found))


def resolve_requested_papers(question: str, document_names: list[str]) -> list[ResolvedPaper]:
    """Resolve named papers to one indexed document each.

    The first pattern is the preferred filename pattern.  This makes duplicate
    or older versions deterministic while allowing the registry to work with a
    partially indexed corpus.
    """
    catalog = sorted(document_names, key=str.lower)
    resolved: list[ResolvedPaper] = []
    for key in extract_entities(question):
        spec = next(item for item in PAPER_REGISTRY if item.key == key)
        selected = next(
            (
                name
                for pattern in spec.filename_patterns
                for name in catalog
                if pattern in name.lower()
            ),
            None,
        )
        if selected is not None:
            resolved.append(ResolvedPaper(key=key, document_name=selected))
    return resolved


def focused_query(key: str, question: str) -> str:
    """Add paper-specific method vocabulary to a document-local query."""
    spec = next(item for item in PAPER_REGISTRY if item.key == key)
    terms = " ".join(spec.retrieval_terms)
    return f"{key} {terms} core method architecture mechanism contribution {question}"
