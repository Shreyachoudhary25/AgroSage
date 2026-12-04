"""Tests for agrosage.tools: the functions the agent can call."""

from types import SimpleNamespace

from agrosage import tools
from agrosage.rag.chunker import Chunk
from agrosage.rag.pipeline import Retriever
from agrosage.rag.vector_store import VectorStore
from agrosage.tools import KnowledgeTool, get_weather_forecast, load_knowledge_tool
from agrosage.weather import WeatherError

CHUNKS = [
    Chunk(text="Rice grows best in flooded paddy fields.", source="rice.pdf", page=1),
    Chunk(text="Wheat prefers well drained loam soil.", source="soil.pdf", page=2),
]


def make_knowledge_tool(embedder, top_k=1):
    store = VectorStore(dimension=embedder.dimension)
    store.add(CHUNKS, embedder.embed([chunk.text for chunk in CHUNKS]))
    return KnowledgeTool(Retriever(store, embedder, top_k=top_k))


# --- search_farming_documents ----------------------------------------------


def test_search_returns_numbered_excerpts(fake_embedder):
    tool = make_knowledge_tool(fake_embedder)

    result = tool.search_farming_documents("What soil does wheat prefer?")

    assert result == {
        "status": "success",
        "excerpts": [
            {
                "number": 1,
                "source": "soil.pdf",
                "page": 2,
                "text": "Wheat prefers well drained loam soil.",
            }
        ],
    }


def test_numbers_continue_across_searches_until_reset(fake_embedder):
    tool = make_knowledge_tool(fake_embedder)

    tool.search_farming_documents("wheat loam soil")
    second = tool.search_farming_documents("rice paddy fields")
    assert second["excerpts"][0]["number"] == 2
    assert len(tool.retrieved) == 2

    tool.reset()
    assert tool.retrieved == []
    assert tool.search_farming_documents("rice paddy")["excerpts"][0]["number"] == 1


def test_search_with_nothing_relevant_reports_no_results(fake_embedder):
    tool = make_knowledge_tool(fake_embedder)

    result = tool.search_farming_documents("tractor engine maintenance")

    assert result["status"] == "no_results"
    assert tool.retrieved == []


def test_search_without_knowledge_base_reports_no_results():
    result = KnowledgeTool(retriever=None).search_farming_documents("rice")

    assert result["status"] == "no_results"
    assert "No documents" in result["message"]


# --- load_knowledge_tool ---------------------------------------------------


def test_load_knowledge_tool_without_index_gives_an_empty_tool(tmp_path):
    tool = load_knowledge_tool(index_dir=tmp_path)

    assert tool.chunk_count == 0
    assert tool.search_farming_documents("rice")["status"] == "no_results"


def test_load_knowledge_tool_with_damaged_index_gives_an_empty_tool(tmp_path):
    (tmp_path / "index.faiss").write_text("not a real index")
    (tmp_path / "chunks.json").write_text("[]")

    assert load_knowledge_tool(index_dir=tmp_path).chunk_count == 0


def test_chunk_count_reports_knowledge_base_size(fake_embedder):
    assert make_knowledge_tool(fake_embedder).chunk_count == 2


# --- get_weather_forecast --------------------------------------------------
# monkeypatch swaps the real functions for fakes during one test, so the tool
# is tested without the internet.


def test_weather_tool_returns_report_text(monkeypatch):
    calls = []

    fake_report = SimpleNamespace(forecast=[SimpleNamespace(date="2026-12-04")])

    def fake_get_weather(place, days):
        calls.append((place, days))
        return fake_report

    monkeypatch.setattr(tools, "get_weather", fake_get_weather)
    monkeypatch.setattr(tools, "format_report", lambda report: "formatted report")

    result = get_weather_forecast("Pune", days=2)

    assert result == {
        "status": "success",
        "today": "2026-12-04",
        "report": "formatted report",
    }
    assert calls == [("Pune", 2)]


def test_weather_tool_reports_errors_instead_of_raising(monkeypatch):
    def failing_get_weather(place, days):
        raise WeatherError("No place called 'Atlantis' was found.")

    monkeypatch.setattr(tools, "get_weather", failing_get_weather)

    result = get_weather_forecast("Atlantis")

    assert result == {
        "status": "error",
        "message": "No place called 'Atlantis' was found.",
    }
