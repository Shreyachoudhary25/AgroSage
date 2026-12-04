"""Tests for agrosage.api.

FastAPI's TestClient sends requests straight to the app in memory, so no
server needs to be running. The agent is replaced by a fake.
"""

import pytest
from fastapi.testclient import TestClient

from agrosage.agent import AgentAnswer
from agrosage.api import MAX_MESSAGE_LENGTH, create_app
from agrosage.assistant import AssistantError
from agrosage.rag.pipeline import Source


class FakeAgent:
    """Stands in for AgroAgent; records the questions it is asked."""

    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def ask(self, question, session_id="default"):
        self.calls.append((question, session_id))
        if self.error:
            raise self.error
        return AgentAnswer(
            text="Irrigate in the morning [1].",
            tools_used=["search_farming_documents"],
            sources=[Source(source="guide.pdf", page=3)],
        )


@pytest.fixture
def agent():
    return FakeAgent()


@pytest.fixture
def client(agent):
    return TestClient(create_app(agent=agent, knowledge_base_chunks=42))


def test_health_reports_ok_and_chunk_count(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "knowledge_base_chunks": 42}


def test_chat_returns_answer_tools_and_sources(client, agent):
    response = client.post("/chat", json={"message": "When should I irrigate?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Irrigate in the morning [1]."
    assert body["tools_used"] == ["search_farming_documents"]
    assert body["sources"] == [{"source": "guide.pdf", "page": 3}]
    assert agent.calls[0][0] == "When should I irrigate?"


def test_chat_creates_a_session_id_when_none_is_sent(client, agent):
    body = client.post("/chat", json={"message": "Hello"}).json()

    assert len(body["session_id"]) == 32  # a random hex id
    assert agent.calls[0][1] == body["session_id"]


def test_chat_keeps_the_session_id_it_is_given(client, agent):
    body = client.post(
        "/chat", json={"message": "And for wheat?", "session_id": "chat-7"}
    ).json()

    assert body["session_id"] == "chat-7"
    assert agent.calls == [("And for wheat?", "chat-7")]


@pytest.mark.parametrize(
    "payload",
    [
        {},  # message missing
        {"message": ""},  # empty
        {"message": "   "},  # only spaces
        {"message": "x" * (MAX_MESSAGE_LENGTH + 1)},  # too long
    ],
)
def test_invalid_messages_are_rejected(client, agent, payload):
    response = client.post("/chat", json=payload)

    assert response.status_code == 422
    assert agent.calls == []


def test_agent_failure_returns_502_with_the_reason():
    failing = FakeAgent(error=AssistantError("The agent could not answer: 503"))
    client = TestClient(create_app(agent=failing))

    response = client.post("/chat", json={"message": "Hello"})

    assert response.status_code == 502
    assert response.json() == {"detail": "The agent could not answer: 503"}
