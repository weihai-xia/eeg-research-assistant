"""Local CPU embeddings; no API key or LLM is required."""

from sentence_transformers import SentenceTransformer


class LocalEmbedder:
    def __init__(self, model_name: str) -> None:
        self.model = SentenceTransformer(model_name, device="cpu")

    def embed_documents(
        self,
        texts: list[str],
        *,
        show_progress_bar: bool = True,
    ) -> list[list[float]]:
        vectors = self.model.encode_document(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=show_progress_bar,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode_query(
            text, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )
        return vector.tolist()
