"""Configuration read from environment variables with safe local defaults."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    app_env: str = os.getenv("APP_ENV", "development")
    log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()
    cors_origins_raw: str = os.getenv("CORS_ORIGINS", "")
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    collection_name: str = os.getenv("QDRANT_COLLECTION", "eeg_papers")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen3:4b-instruct")
    ollama_timeout_seconds: float = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "300"))
    # Ten chunks preserve relevant pages after the corpus grows while keeping
    # the prompt bounded. On the 33-question / 103-paper benchmark, limit=10
    # retains 33/33 expected documents, pages, and keywords.
    retrieval_limit: int = int(os.getenv("RETRIEVAL_LIMIT", "10"))
    # The expanded corpus contains valid evidence with scores around 0.43;
    # 0.40 avoids rejecting those answers while still filtering weak matches.
    min_retrieval_score: float = float(os.getenv("MIN_RETRIEVAL_SCORE", "0.40"))
    lexical_weight: float = float(os.getenv("LEXICAL_WEIGHT", "0.50"))
    agent_comparison_chunks_per_paper: int = int(
        os.getenv("AGENT_COMPARISON_CHUNKS_PER_PAPER", "3")
    )
    agent_summary_chunks_per_paper: int = int(
        os.getenv("AGENT_SUMMARY_CHUNKS_PER_PAPER", "2")
    )

    @property
    def cors_origins(self) -> tuple[str, ...]:
        """Return configured browser origins without accepting blank entries."""
        return tuple(origin.strip() for origin in self.cors_origins_raw.split(",") if origin.strip())

    def __post_init__(self) -> None:
        if not self.app_env.strip():
            raise ValueError("APP_ENV must not be empty")
        if self.log_level not in {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}:
            raise ValueError("LOG_LEVEL must be CRITICAL, ERROR, WARNING, INFO, or DEBUG")
        if self.chunk_size < 1:
            raise ValueError("CHUNK_SIZE must be positive")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be non-negative and smaller than CHUNK_SIZE")
        if self.retrieval_limit < 1:
            raise ValueError("RETRIEVAL_LIMIT must be positive")
        if not -1 <= self.min_retrieval_score <= 1:
            raise ValueError("MIN_RETRIEVAL_SCORE must be between -1 and 1")
        if not 0 <= self.lexical_weight <= 1:
            raise ValueError("LEXICAL_WEIGHT must be between 0 and 1")
        if self.agent_comparison_chunks_per_paper < 1:
            raise ValueError("AGENT_COMPARISON_CHUNKS_PER_PAPER must be positive")
        if self.agent_summary_chunks_per_paper < 1:
            raise ValueError("AGENT_SUMMARY_CHUNKS_PER_PAPER must be positive")
        if self.ollama_timeout_seconds <= 0:
            raise ValueError("OLLAMA_TIMEOUT_SECONDS must be positive")
