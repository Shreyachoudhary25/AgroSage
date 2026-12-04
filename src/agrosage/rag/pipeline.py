"""Step 5 of RAG: the two jobs that use all the other pieces.

1. build_index  (done once, or whenever PDFs change)
       PDFs -> pages -> chunks -> vectors -> FAISS index saved on disk

2. RagAssistant.ask  (done for every question)
       question -> vector -> closest chunks -> prompt with those chunks -> Gemini
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

from agrosage.assistant import AgroAssistant
from agrosage.rag.chunker import chunk_pages
from agrosage.rag.pdf_loader import PdfError, load_pdf
from agrosage.rag.vector_store import SearchResult, VectorStore

DEFAULT_TOP_K = 4  # how many chunks to give Gemini per question
# Chunks scoring below this are treated as "not really about the question".
DEFAULT_MIN_SCORE = 0.3


class RagError(Exception):
    """Raised when the knowledge base cannot be built."""


@dataclass
class IngestReport:
    """What build_index did, so the caller can tell the user."""

    files: list[str] = field(default_factory=list)  # PDFs indexed successfully
    skipped: dict[str, str] = field(default_factory=dict)  # file name -> reason
    pages: int = 0
    chunks: int = 0


@dataclass(frozen=True)
class Source:
    """A citation: where a piece of the answer came from."""

    source: str  # PDF file name
    page: int


@dataclass(frozen=True)
class RagAnswer:
    """An answer plus the document pages it was based on (may be empty)."""

    text: str
    sources: list[Source]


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


def build_prompt(question: str, results: list[SearchResult]) -> str:
    """Write the message sent to Gemini: numbered excerpts, then the question."""
    excerpts = "\n\n".join(
        f"[{number}] (from {result.chunk.source}, page {result.chunk.page})\n"
        f"{result.chunk.text}"
        for number, result in enumerate(results, start=1)
    )
    return (
        "Answer the question using the document excerpts below.\n"
        "- Base your answer on the excerpts and cite them like [1] or [2].\n"
        "- If the excerpts do not contain the answer, say so clearly, then give "
        "your best general answer and mark it as general knowledge.\n\n"
        f"Excerpts:\n{excerpts}\n\n"
        f"Question: {question}"
    )


def cited_numbers(answer: str) -> set[int]:
    """Find excerpt numbers cited in an answer: "[1]" and "[2, 3]" -> {1, 2, 3}."""
    numbers = set()
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        numbers.update(int(n) for n in re.findall(r"\d+", group))
    return numbers


class Retriever:
    """Finds the chunks most relevant to a question.

    This is the "R" of RAG on its own. Both RagAssistant (below) and the
    agent's document-search tool (agrosage.tools) use it.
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


class RagAssistant:
    """Answers questions using the knowledge base first, Gemini second.

    This is the "manual" RAG flow from Phase 3: our code always searches, then
    asks Gemini. In Phase 5 the agent (agrosage.agent) decides for itself when
    to search, so the chat uses the agent instead; this class remains as the
    simplest complete example of RAG.
    """

    def __init__(
        self,
        assistant: AgroAssistant,
        store: VectorStore,
        embedder,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SCORE,
    ):
        self._assistant = assistant
        self._retriever = Retriever(store, embedder, top_k, min_score)

    def retrieve(self, question: str) -> list[SearchResult]:
        """Find the chunks most relevant to the question."""
        return self._retriever.search(question)

    def ask(self, question: str) -> RagAnswer:
        """Answer a question, citing documents when relevant ones exist.

        If nothing in the knowledge base is relevant, the question goes to
        Gemini unchanged and the answer has no sources.

        Raises:
            ValueError: if the question is empty.
            AssistantError: if the Gemini call fails.
        """
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")

        results = self.retrieve(question)
        if not results:
            return RagAnswer(text=self._assistant.ask(question), sources=[])

        text = self._assistant.ask(build_prompt(question, results))

        # Keep only the excerpts Gemini actually cited, e.g. "[1]" or "[1, 3]".
        # If it cited none, fall back to listing everything it was given.
        cited = cited_numbers(text)
        used = [r for n, r in enumerate(results, start=1) if n in cited] or results
        return RagAnswer(text=text, sources=unique_sources(used))
