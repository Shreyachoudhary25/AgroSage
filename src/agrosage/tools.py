"""The tools the AI agent can call.

A "tool" is an ordinary Python function that we hand to the agent. Gemini
never runs code itself: it reads each tool's name, parameters, and docstring,
and when it wants one it replies "please call this function with these
arguments". ADK then calls the function and sends the result back to Gemini.

That is why the docstrings below are written for the model: they are the only
description of the tool that Gemini sees.

Tools return dictionaries with a "status" key so the model can tell success
from failure and explain a failure to the user instead of crashing.
"""

import logging
from pathlib import Path

from agrosage.config import INDEX_DIR
from agrosage.rag.pipeline import Retriever
from agrosage.rag.vector_store import (
    INDEX_FILE,
    SearchResult,
    VectorStore,
    VectorStoreError,
)
from agrosage.weather import WeatherError, format_report, get_weather

logger = logging.getLogger(__name__)


class KnowledgeTool:
    """Searches the PDF knowledge base on the agent's behalf.

    It is a class rather than a plain function because it needs two things a
    plain function cannot hold: the retriever to search with, and a record of
    what it found during the current question (used to list sources).
    """

    def __init__(self, retriever: Retriever | None):
        """retriever is None when no knowledge base has been built yet."""
        self._retriever = retriever
        self.retrieved: list[SearchResult] = []  # everything found this question

    @property
    def chunk_count(self) -> int:
        """How many chunks can be searched (0 when there is no knowledge base)."""
        return len(self._retriever) if self._retriever is not None else 0

    def reset(self) -> None:
        """Forget earlier results. Called at the start of every question."""
        self.retrieved = []

    def search_farming_documents(self, query: str) -> dict:
        """Search the user's own farming documents (PDFs) for relevant passages.

        Use this for any question about crops, soil, irrigation, fertilizers,
        pests, or farming practices, before answering from general knowledge.

        Args:
            query: What to look for, phrased as a short question or topic.

        Returns:
            A dict with "status". On "success", "excerpts" is a list of
            passages, each with a "number" to cite like [1], plus "source"
            (file name), "page", and "text". "no_results" means the documents
            do not cover the topic.
        """
        if self._retriever is None:
            return {
                "status": "no_results",
                "message": "No documents have been added to the knowledge base.",
            }

        results = self._retriever.search(query)
        if not results:
            return {
                "status": "no_results",
                "message": "The documents contain nothing relevant to this query.",
            }

        # Numbers continue across searches in one question, so [3] is unique.
        first_number = len(self.retrieved) + 1
        self.retrieved.extend(results)
        return {
            "status": "success",
            "excerpts": [
                {
                    "number": number,
                    "source": result.chunk.source,
                    "page": result.chunk.page,
                    "text": result.chunk.text,
                }
                for number, result in enumerate(results, start=first_number)
            ],
        }


def load_knowledge_tool(index_dir: Path = INDEX_DIR) -> KnowledgeTool:
    """Build the document-search tool from the saved index, if there is one.

    Used by both the terminal chat and the web API. When no index exists (or
    it is damaged), the returned tool simply reports "no results", so the
    agent still works without documents. Check `.chunk_count` to see which.
    """
    if not (Path(index_dir) / INDEX_FILE).is_file():
        return KnowledgeTool(retriever=None)

    try:
        store = VectorStore.load(index_dir)
    except VectorStoreError as exc:
        logger.warning("Knowledge base could not be loaded: %s", exc)
        return KnowledgeTool(retriever=None)

    # Imported here because loading the embedding model takes a few seconds,
    # and it is only needed when a knowledge base exists.
    from agrosage.rag.embedder import Embedder

    return KnowledgeTool(Retriever(store, Embedder()))


def get_weather_forecast(place: str, days: int = 3) -> dict:
    """Get the current weather and a daily forecast for a place.

    Use this whenever the user asks about weather, rain, temperature, or
    whether conditions suit a farming activity (sowing, spraying, irrigating,
    harvesting) in a named place.

    Args:
        place: A city, town, or village name, for example "Pune".
        days: Number of forecast days, from 1 to 7, starting today.

    Returns:
        A dict with "status". On "success", "today" is today's date at that
        place and "report" is the weather as text (the first forecast day is
        today). On "error", "message" explains what went wrong.
    """
    try:
        report = get_weather(place, days)
    except WeatherError as exc:
        return {"status": "error", "message": str(exc)}
    return {
        "status": "success",
        # The model does not know the date, so we tell it which day is today.
        "today": report.forecast[0].date,
        "report": format_report(report),
    }
