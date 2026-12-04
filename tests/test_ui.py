"""Tests for the Streamlit page (agrosage/ui.py).

Streamlit's AppTest runs the page script in memory, without a browser, and
lets a test type into the chat box and read what was drawn. The backend is
replaced with fakes by monkeypatching the api_client functions.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from agrosage import api_client
from agrosage.api_client import BackendError, ChatReply

UI_FILE = str(Path(__file__).parent.parent / "src" / "agrosage" / "ui.py")


@pytest.fixture
def backend(monkeypatch):
    """A fake backend that is healthy and records the messages it receives."""
    calls = []

    def fake_send(base_url, message, session_id=None):
        calls.append((message, session_id))
        return ChatReply(
            answer="Irrigate in the morning [1].",
            tools_used=["search_farming_documents"],
            sources=[{"source": "guide.pdf", "page": 3}],
            session_id="abc123",
        )

    monkeypatch.setattr(api_client, "check_health", lambda base_url: 42)
    monkeypatch.setattr(api_client, "send_message", fake_send)
    return calls


def all_text(app):
    """Everything written on the page, joined together for easy searching."""
    elements = [*app.markdown, *app.caption, *app.error, *app.success]
    return "\n".join(element.value for element in elements)


def test_page_loads_and_shows_backend_status(backend):
    app = AppTest.from_file(UI_FILE).run()

    assert not app.exception
    assert "AgroSage" in app.title[0].value
    assert "Backend connected" in all_text(app)
    assert "42 chunks" in all_text(app)


def test_sending_a_message_shows_the_answer_tools_and_sources(backend):
    app = AppTest.from_file(UI_FILE).run()

    app.chat_input[0].set_value("When should I irrigate?").run()

    assert not app.exception
    assert backend == [("When should I irrigate?", None)]
    text = all_text(app)
    assert "When should I irrigate?" in text
    assert "Irrigate in the morning [1]." in text
    assert "Searched your documents" in text
    assert "guide.pdf, page 3" in text


def test_follow_up_message_reuses_the_session_id(backend):
    app = AppTest.from_file(UI_FILE).run()

    app.chat_input[0].set_value("First question").run()
    app.chat_input[0].set_value("Second question").run()

    assert backend == [("First question", None), ("Second question", "abc123")]


def test_new_conversation_clears_history_and_session(backend):
    app = AppTest.from_file(UI_FILE).run()
    app.chat_input[0].set_value("First question").run()

    app.button[0].click().run()

    assert "First question" not in all_text(app)
    app.chat_input[0].set_value("Fresh start").run()
    assert backend[-1] == ("Fresh start", None)


def test_backend_down_shows_error_and_disables_the_chat_box(monkeypatch):
    def down(base_url):
        raise BackendError("The backend is not reachable at http://127.0.0.1:8000.")

    monkeypatch.setattr(api_client, "check_health", down)

    app = AppTest.from_file(UI_FILE).run()

    assert not app.exception
    assert "not reachable" in all_text(app)
    assert app.chat_input[0].disabled


def test_failed_answer_shows_an_error_and_keeps_the_page_working(backend, monkeypatch):
    def failing_send(base_url, message, session_id=None):
        raise BackendError("Gemini is overloaded")

    monkeypatch.setattr(api_client, "send_message", failing_send)
    app = AppTest.from_file(UI_FILE).run()

    app.chat_input[0].set_value("Hello").run()

    assert not app.exception
    assert "Gemini is overloaded" in all_text(app)
