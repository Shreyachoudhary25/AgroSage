"""Tests for agrosage.assistant.

These tests never call the real Gemini API. Instead they give AgroAssistant a
small fake client, so they are fast, free, and work without an API key.
"""

from types import SimpleNamespace

import pytest
from google.genai import errors

from agrosage.assistant import SYSTEM_INSTRUCTION, AgroAssistant, AssistantError
from agrosage.config import Settings

SETTINGS = Settings(google_api_key="test-key", gemini_model="test-model")


class FakeChat:
    """Stands in for a Gemini chat session."""

    def __init__(self, reply_text="Water rice fields regularly.", error=None):
        self.reply_text = reply_text
        self.error = error
        self.messages = []  # records what the assistant sent

    def send_message(self, message):
        self.messages.append(message)
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.reply_text)


class FakeClient:
    """Stands in for genai.Client; hands out the FakeChat it was given."""

    def __init__(self, chat):
        self._chat = chat
        self.create_kwargs = None
        self.chats = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.create_kwargs = kwargs
        return self._chat


def test_ask_returns_reply_text():
    chat = FakeChat(reply_text="Use drip irrigation.")
    assistant = AgroAssistant(SETTINGS, client=FakeClient(chat))

    assert assistant.ask("How do I save water?") == "Use drip irrigation."
    assert chat.messages == ["How do I save water?"]


def test_chat_is_created_with_model_and_system_instruction():
    client = FakeClient(FakeChat())

    AgroAssistant(SETTINGS, client=client)

    assert client.create_kwargs["model"] == "test-model"
    assert client.create_kwargs["config"].system_instruction == SYSTEM_INSTRUCTION


def test_empty_question_is_rejected_without_calling_gemini():
    chat = FakeChat()
    assistant = AgroAssistant(SETTINGS, client=FakeClient(chat))

    with pytest.raises(ValueError):
        assistant.ask("   ")
    assert chat.messages == []


def test_api_error_becomes_assistant_error():
    api_error = errors.APIError(401, {"error": {"message": "API key not valid"}})
    assistant = AgroAssistant(SETTINGS, client=FakeClient(FakeChat(error=api_error)))

    with pytest.raises(AssistantError, match="Gemini API request failed"):
        assistant.ask("What is loam soil?")


def test_network_problem_becomes_assistant_error():
    # A timeout or lost connection is not an APIError; it must still be handled.
    timeout = TimeoutError("request timed out")
    assistant = AgroAssistant(SETTINGS, client=FakeClient(FakeChat(error=timeout)))

    with pytest.raises(AssistantError, match="Could not reach Gemini"):
        assistant.ask("What is loam soil?")


def test_empty_reply_becomes_assistant_error():
    assistant = AgroAssistant(SETTINGS, client=FakeClient(FakeChat(reply_text=None)))

    with pytest.raises(AssistantError, match="empty response"):
        assistant.ask("What is loam soil?")
