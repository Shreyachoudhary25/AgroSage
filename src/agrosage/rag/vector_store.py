"""Step 4 of RAG: store chunk vectors in FAISS and search them.

FAISS only stores numbers. It answers "which stored vectors are closest to
this one?" with row positions (0, 1, 2, ...). We keep the chunks in a normal
Python list in the same order, so position N in FAISS is chunk N in the list.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np

from agrosage.rag.chunker import Chunk

INDEX_FILE = "index.faiss"  # the vectors (binary, written by FAISS)
CHUNKS_FILE = "chunks.json"  # the matching text and sources (readable JSON)


class VectorStoreError(Exception):
    """Raised when the vector store is used incorrectly or cannot be loaded."""


@dataclass(frozen=True)
class SearchResult:
    """One retrieved chunk and how similar it is to the query (max 1.0)."""

    chunk: Chunk
    score: float


class VectorStore:
    """An in-memory FAISS index plus the chunks it describes."""

    def __init__(self, dimension: int):
        # IndexFlatIP = exact search using inner product. With normalized
        # vectors that is cosine similarity. "Flat" means it compares against
        # every vector, which is simple and plenty fast for thousands of chunks.
        self._index = faiss.IndexFlatIP(dimension)
        self._chunks: list[Chunk] = []

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """Add chunks and their vectors (row i of vectors belongs to chunks[i])."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self._index.d:
            raise VectorStoreError(
                f"Expected vectors of shape (n, {self._index.d}), got {vectors.shape}."
            )
        if len(chunks) != vectors.shape[0]:
            raise VectorStoreError("Number of chunks and vectors must match.")

        self._index.add(vectors)
        self._chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, k: int = 4) -> list[SearchResult]:
        """Return the k chunks most similar to the query, best first."""
        if len(self) == 0:
            return []

        query = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self._index.d:
            raise VectorStoreError(
                f"Query has {query.shape[1]} dimensions, index has {self._index.d}."
            )

        scores, positions = self._index.search(query, min(k, len(self)))
        return [
            SearchResult(chunk=self._chunks[position], score=float(score))
            for score, position in zip(scores[0], positions[0])
            if position != -1  # FAISS uses -1 for "no result"
        ]

    def save(self, folder: Path) -> None:
        """Write the index and chunks to a folder so they survive restarts."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(folder / INDEX_FILE))
        chunks_json = json.dumps([asdict(chunk) for chunk in self._chunks], indent=2)
        (folder / CHUNKS_FILE).write_text(chunks_json, encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "VectorStore":
        """Read a store previously written by save().

        Raises:
            VectorStoreError: if the files are missing or do not match.
        """
        folder = Path(folder)
        index_path = folder / INDEX_FILE
        chunks_path = folder / CHUNKS_FILE
        if not index_path.is_file() or not chunks_path.is_file():
            raise VectorStoreError(f"No saved index found in {folder}.")

        try:
            index = faiss.read_index(str(index_path))
            records = json.loads(chunks_path.read_text(encoding="utf-8"))
            chunks = [Chunk(**record) for record in records]
        except (RuntimeError, ValueError, TypeError) as exc:
            raise VectorStoreError(f"Saved index in {folder} is damaged: {exc}") from exc

        if index.ntotal != len(chunks):
            raise VectorStoreError("Saved index and chunks file are out of sync.")

        store = cls(index.d)
        store._index = index
        store._chunks = chunks
        return store
