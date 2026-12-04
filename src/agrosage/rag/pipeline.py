"""Step 5 of RAG: the two jobs that use all the other pieces.

1. build_index  (done once, or whenever PDFs change)
       PDFs -> pages -> chunks -> vectors -> FAISS index saved on disk

2. Retriever.search  (done whenever the agent searches the documents)
       question -> vector -> closest chunks
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

from agrosage.rag.chunker import chunk_pages
from agrosage.rag.pdf_loader import PdfError, load_pdf
from agrosage.rag.vector_store import SearchResult, VectorStore

DEFAULT_TOP_K = 4
DEFAULT_MIN_SCORE = 0.3


class RagError(Exception):
    """Raised when the knowledge base cannot be built."""


@dataclass
class IngestReport:
    """What build_index did, so the caller can tell the user."""

    files: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    pages: int = 0
    chunks: int = 0


@dataclass(frozen=True)
class Source:
    """A citation: where a piece of the answer came from."""

    source: str
    page: int


def build_index(pdf_dir: Path, index_dir: Path, embedder) -> IngestReport:
    """Read every PDF in pdf_dir and save a searchable index to index_dir.

    A PDF that cannot be read is skipped (and listed in the report) instead of
    stopping the whole run.

    Raises:
        RagError: if there are no PDFs, or none of them could be used.
    """
    pdf_dir = Path(pdf_dir)
    pdf_paths = sorted(pdf_dir.glob("*.pdf")) if pdf_dir.is_dir() else []
    if not pdf_paths:
        raise RagError(f"No PDF files found in {pdf_dir}. Add some and run again.")

    report = IngestReport()
    all_chunks = []
    for path in pdf_paths:
        try:
            pages = load_pdf(path)
        except PdfError as exc:
            report.skipped[path.name] = str(exc)
            continue
        all_chunks.extend(chunk_pages(pages))
        report.files.append(path.name)
        report.pages += len(pages)

    if not all_chunks:
        raise RagError("None of the PDFs contained usable text.")

    vectors = embedder.embed([chunk.text for chunk in all_chunks])
    store = VectorStore(dimension=vectors.shape[1])
    store.add(all_chunks, vectors)
    store.save(index_dir)

    report.chunks = len(all_chunks)
    return report


def cited_numbers(answer: str) -> set[int]:
    """Find excerpt numbers cited in an answer: "[1]" and "[2, 3]" -> {1, 2, 3}."""
    numbers = set()
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        numbers.update(int(n) for n in re.findall(r"\d+", group))
    return numbers


class Retriever:
    """Finds the chunks most relevant to a question.

    This is the "R" of RAG. The agent's document-search tool
    (agrosage.tools) uses it.
    """

    def __init__(
        self,
        store: VectorStore,
        embedder,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SCORE,
    ):
        self._store = store
        self._embedder = embedder
        self._top_k = top_k
        self._min_score = min_score

    def __len__(self) -> int:
        """Number of chunks in the knowledge base."""
        return len(self._store)

    def search(self, question: str) -> list[SearchResult]:
        """Return up to top_k chunks scoring at least min_score, best first."""
        query_vector = self._embedder.embed([question])[0]
        results = self._store.search(query_vector, k=self._top_k)
        return [result for result in results if result.score >= self._min_score]


def unique_sources(results: list[SearchResult]) -> list[Source]:
    """List each (file, page) once, in the order it was retrieved."""
    sources = []
    for result in results:
        source = Source(source=result.chunk.source, page=result.chunk.page)
        if source not in sources:
            sources.append(source)
    return sources
