"""Minimal local Ollama chat client used by the RAG service."""

import httpx


class OllamaProvider:
    def __init__(self, *, base_url: str, model: str, timeout_seconds: float = 300) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def answer(self, *, question: str, context: str) -> str:
        system_prompt = """You are a research assistant for EEG papers.
Answer only from the supplied evidence. Cite every factual claim with one or more
inline labels such as [Evidence 1] or [Evidence 2]. Use only the evidence labels
provided in the context; never invent citation numbers, paper names, page numbers,
methods, or experimental results. If the exact term is not stated but the evidence
supports a reasonable interpretation, clearly label it as an inference and cite it.
If the evidence cannot support an answer, say exactly that the evidence is
insufficient and explain briefly what is missing."""
        user_prompt = f"""Evidence:\n{context}\n\nQuestion: {question}"""
        return self._chat(system_prompt=system_prompt, user_prompt=user_prompt)

    def answer_source(self, *, question: str, document: str, context: str) -> str:
        """Extract only claims that one paper directly supports."""
        system_prompt = """You extract evidence from one EEG research paper.
Use only the supplied evidence and do not infer facts from paper names. Return
exactly this structure:

Source: <document name>
- <directly supported claim> [Evidence N]
- <directly supported claim> [Evidence N]

Use at most two short bullets. If the evidence does not support the requested
aspect, return exactly:
Source: <document name>
- Evidence is insufficient for the requested aspect.

Never discuss, compare, or attribute claims to another paper or method in this
source-specific note, even if the question names several papers. A comparison
question is not itself a reason to refuse: extract this document's directly
supported mechanism for the relevant aspect. For example, when the evidence
mentions hyperbolic, hierarchical, regional, attention, or multimodal modeling,
state that document-specific mechanism with its Evidence label."""
        user_prompt = (
            f"Document: {document}\nQuestion: {question}\n\n"
            f"Evidence from this document only:\n{context}"
        )
        return self._chat(system_prompt=system_prompt, user_prompt=user_prompt)

    def answer_related_mechanism(self, *, question: str, document: str, context: str) -> str:
        """Extract cited fallback evidence for a paper in a limited comparison."""
        system_prompt = """You extract one related method detail from one EEG paper.
The requested comparison dimension was not directly supported. State one method,
architecture, attention, representation, or adaptation mechanism that the
supplied evidence directly supports. Return exactly one bullet with a valid
Evidence label. Do not claim that the paper lacks a method, does not discuss a
concept, or cannot be compared. If no related mechanism is supported, return
exactly: Evidence is insufficient for the requested aspect."""
        user_prompt = (
            f"Document: {document}\nQuestion: {question}\n\n"
            f"Evidence from this document only:\n{context}"
        )
        return self._chat(system_prompt=system_prompt, user_prompt=user_prompt)

    def synthesize_multi_hop(self, *, question: str, source_notes: str) -> str:
        """Compose a comparison from already grounded per-source notes."""
        system_prompt = """You synthesize a multi-paper EEG answer from grounded source notes.
Do not add facts beyond the notes. Preserve the Evidence labels already present
in the notes. Return exactly this structure:

Question:
<repeat the question>

Papers considered:
- <paper name>

Per-paper evidence:
- <paper or method>: <one supported finding> [Evidence N]

Shared findings:
- <shared finding, or "None established from the evidence"> [Evidence N] [Evidence M]

Key differences:
- <directly supported difference, or "None established from the evidence"> [Evidence N] [Evidence M]

Limitations / insufficient evidence:
- <missing or non-comparable evidence, or "None identified">

Sources:
- <source citation summary with the existing Evidence labels>

If any required source note says evidence is insufficient, state that limitation
in its bullet without an Evidence label. Never write placeholder labels such as
`[Evidence N]` or `[Evidence M]`, and never use label ranges such as
`[Evidence 2-4]` or `[Evidence 2–4]`; write each label separately. If a source
note contains `Comparison limitation:`, copy that exact limitation into the
Limitations section without turning it into a factual claim. Do not claim that
all papers solve the same task unless the notes say so."""
        user_prompt = f"Question: {question}\n\nGrounded source notes:\n{source_notes}"
        return self._chat(system_prompt=system_prompt, user_prompt=user_prompt)

    def repair_answer(
        self,
        *,
        question: str,
        context: str,
        draft: str,
        failures: list[str],
    ) -> str:
        """Make one bounded, evidence-only correction after validation fails."""
        system_prompt = """You repair a grounded EEG research answer after citation validation failed.
Use only the supplied evidence. Remove unsupported claims rather than guessing.
Every factual bullet must include valid [Evidence N] labels from the evidence.
Keep the requested answer structure and return only the corrected answer. For a
multi-paper comparison, preserve these headings exactly: Question:, Papers
considered:, Per-paper evidence:, Shared findings:, Key differences:,
Limitations / insufficient evidence:, Sources:."""
        feedback = "\n".join(f"- {failure}" for failure in failures[:5])
        user_prompt = (
            f"Question: {question}\n\nEvidence:\n{context}\n\n"
            f"Draft:\n{draft}\n\nValidation failures:\n{feedback}"
        )
        return self._chat(system_prompt=system_prompt, user_prompt=user_prompt)

    def _chat(self, *, system_prompt: str, user_prompt: str) -> str:
        response = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "keep_alive": "10m",
                # Qwen3 otherwise spends substantial CPU time on hidden
                # chain-of-thought before producing a short, evidence-bound
                # extraction. The RAG pipeline already decomposes the task
                # and validates citations, so direct answering is preferable.
                "think": False,
                "options": {"temperature": 0},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        content = response.json().get("message", {}).get("content", "").strip()
        if not content:
            raise RuntimeError("Ollama returned an empty answer")
        return content
