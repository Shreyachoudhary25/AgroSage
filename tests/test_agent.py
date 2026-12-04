"""Tests for agrosage.agent.

The real ADK runner would call Gemini, so these tests give AgroAgent a fake
runner that replays a prepared list of events. That checks our own logic:
collecting tool names, reading the final reply, and choosing sources.
"""

from types import SimpleNamespace

import pytest

from agrosage.agent import AgroAgent, build_agent
from agrosage.assistant import AssistantError
from agrosage.config import Settings
from agrosage.rag.chunker import Chunk
from agrosage.rag.pipeline import Source
from agrosage.rag.vector_store import SearchResult
from agrosage.tools import KnowledgeTool

SETTINGS = Settings(google_api_key="test-key", gemini_model="test-model")

RICE = SearchResult(Chunk("Rice likes water.", "rice.pdf", 1), score=0.9)
SOIL = SearchResult(Chunk("Wheat likes loam.", "soil.pdf", 2), score=0.8)


def tool_call_event(*names):
    """An event in which the model asks for one or more tools."""
    return SimpleNamespace(
        get_function_calls=lambda: [SimpleNamespace(name=name) for name in names],
        is_final_response=lambda: False,
        content=None,
    )


def final_event(text):
    """The event that carries the model's final reply."""
    return SimpleNamespace(
        get_function_calls=lambda: [],
        is_final_response=lambda: True,
        content=SimpleNamespace(parts=[SimpleNamespace(text=text)]),
    )


class FakeRunner:
    """Stands in for the ADK Runner; replays events and records its inputs."""

    def __init__(self, events=(), error=None, on_run=None):
        self.events = events
        self.error = error
        self.on_run = on_run  # optional hook, used to simulate a tool running
        self.calls = []

    def run(self, *, user_id, session_id, new_message):
        self.calls.append((session_id, new_message.parts[0].text))
        if self.on_run:
            self.on_run()
        if self.error:
            raise self.error
        yield from self.events


def test_ask_returns_final_text_and_tools_used():
    runner = FakeRunner([tool_call_event("get_weather_forecast"), final_event("Sunny.")])
    agent = AgroAgent(SETTINGS, runner=runner)

    answer = agent.ask("Weather in Pune?")

    assert answer.text == "Sunny."
    assert answer.tools_used == ["get_weather_forecast"]
    assert answer.sources == []
    assert runner.calls == [("default", "Weather in Pune?")]


def test_session_id_is_passed_to_the_runner():
    runner = FakeRunner([final_event("Hello.")])

    AgroAgent(SETTINGS, runner=runner).ask("Hi", session_id="chat-42")

    assert runner.calls[0][0] == "chat-42"


def test_only_cited_documents_become_sources():
    tool = KnowledgeTool(retriever=None)
    runner = FakeRunner(
        [tool_call_event("search_farming_documents"), final_event("Loam suits wheat [2].")],
        on_run=lambda: tool.retrieved.extend([RICE, SOIL]),  # as if the tool ran
    )

    answer = AgroAgent(SETTINGS, knowledge_tool=tool, runner=runner).ask("Wheat soil?")

    assert answer.sources == [Source(source="soil.pdf", page=2)]


def test_all_retrieved_documents_are_listed_when_none_are_cited():
    tool = KnowledgeTool(retriever=None)
    runner = FakeRunner(
        [final_event("Rice likes water and wheat likes loam.")],
        on_run=lambda: tool.retrieved.extend([RICE, SOIL]),
    )

    answer = AgroAgent(SETTINGS, knowledge_tool=tool, runner=runner).ask("Tell me.")

    assert answer.sources == [
        Source(source="rice.pdf", page=1),
        Source(source="soil.pdf", page=2),
    ]


def test_results_from_the_previous_question_are_forgotten():
    tool = KnowledgeTool(retriever=None)
    tool.retrieved.append(RICE)  # left over from an earlier question
    runner = FakeRunner([final_event("It is sunny.")])

    answer = AgroAgent(SETTINGS, knowledge_tool=tool, runner=runner).ask("Weather?")

    assert answer.sources == []


def test_empty_question_is_rejected_without_running_the_agent():
    runner = FakeRunner([final_event("unused")])

    with pytest.raises(ValueError):
        AgroAgent(SETTINGS, runner=runner).ask("   ")
    assert runner.calls == []


def test_runner_failure_becomes_assistant_error():
    runner = FakeRunner(error=RuntimeError("503 high demand"))

    with pytest.raises(AssistantError, match="could not answer"):
        AgroAgent(SETTINGS, runner=runner).ask("Hello?")


def test_missing_final_reply_becomes_assistant_error():
    runner = FakeRunner([tool_call_event("get_weather_forecast")])

    with pytest.raises(AssistantError, match="empty response"):
        AgroAgent(SETTINGS, runner=runner).ask("Hello?")


def test_build_agent_registers_both_tools():
    # Builds the real ADK agent (no network needed) to check the wiring.
    agent = build_agent(SETTINGS, KnowledgeTool(retriever=None))

    tool_names = [tool.__name__ for tool in agent.tools]
    assert tool_names == ["search_farming_documents", "get_weather_forecast"]
    assert agent.model.model == "test-model"
