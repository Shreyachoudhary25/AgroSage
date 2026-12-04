"""Step 3 of RAG: turn text into embedding vectors.

An embedding is a list of numbers that captures the *meaning* of a text.
Texts with similar meaning get vectors that point in similar directions, which
is what lets us search by meaning instead of by exact keywords.
"""

import numpy as np

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    """Wraps a Sentence Transformers model."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one vector per text, as a float32 array of shape (n, dim).

        Vectors are normalized to length 1, so the "inner product" FAISS
        computes equals cosine similarity (1.0 = same meaning, 0 = unrelated).
        """
        vectors = self._model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)
