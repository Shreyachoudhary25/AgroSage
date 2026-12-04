"""Tests for agrosage.api_client, using a fake backend (httpx.MockTransport)."""

import json

import httpx
import pytest

from agrosage.api_client import BackendError, check_health, send_message

BASE_URL = "http://backend.test"
CHAT_REPLY = {
    "answer": "Irrigate in the morning [1].",
    "tools_used": ["search_farming_documents"],
    "sources": [{"source": "guide.pdf", "page": 3}],
    "session_id": "abc123",
}


def make_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_send_message_returns_the_reply_and_posts_the_right_body():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=CHAT_REPLY)

    reply = send_message(BASE_URL, "When to irrigate?", "abc123", make_client(handler))

    assert reply.answer == "Irrigate in the morning [1]."
    assert reply.tools_used == ["search_farming_documents"]
    assert reply.sources == [{"source": "guide.pdf", "page": 3}]
    assert reply.session_id == "abc123"
    assert seen["url"] == f"{BASE_URL}/chat"
    assert seen["body"] == {"message": "When to irrigate?", "session_id": "abc123"}


def test_backend_error_detail_is_passed_on():
    client = make_client(
        lambda request: httpx.Response(502, json={"detail": "Gemini is overloaded"})
    )

    with pytest.raises(BackendError, match="Gemini is overloaded"):
        send_message(BASE_URL, "Hello", client=client)


def test_error_without_readable_detail_reports_the_status_code():
    client = make_client(lambda request: httpx.Response(500, text="boom"))

    with pytest.raises(BackendError, match="HTTP 500"):
        send_message(BASE_URL, "Hello", client=client)


def test_unreachable_backend_raises_backend_error():
    def handler(request):
        raise httpx.ConnectError("connection refused")

    with pytest.raises(BackendError, match="Is the API server running"):
        send_message(BASE_URL, "Hello", client=make_client(handler))


def test_slow_backend_raises_backend_error():
    def handler(request):
        raise httpx.ReadTimeout("too slow")

    with pytest.raises(BackendError, match="too long"):
        send_message(BASE_URL, "Hello", client=make_client(handler))


def test_unexpected_reply_raises_backend_error():
    client = make_client(lambda request: httpx.Response(200, json={"oops": True}))

    with pytest.raises(BackendError, match="unexpected reply"):
        send_message(BASE_URL, "Hello", client=client)


def test_check_health_returns_chunk_count():
    client = make_client(
        lambda request: httpx.Response(
            200, json={"status": "ok", "knowledge_base_chunks": 42}
        )
    )

    assert check_health(BASE_URL, client) == 42


def test_check_health_raises_when_backend_is_down():
    def handler(request):
        raise httpx.ConnectError("connection refused")

    with pytest.raises(BackendError, match="not reachable"):
        check_health(BASE_URL, make_client(handler))
