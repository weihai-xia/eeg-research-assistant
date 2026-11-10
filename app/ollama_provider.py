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
        response = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "keep_alive": "10m",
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
