"""A small client for the AgroSage web API.

The Streamlit page uses these functions to talk to the FastAPI backend. Keeping
the HTTP details here means the page code only deals with simple Python
objects, and this part can be tested without a browser.
"""

from dataclasses import dataclass

import httpx

# The agent may call Gemini several times for one question, so allow plenty
# of time before giving up on a reply.
CHAT_TIMEOUT_SECONDS = 120
HEALTH_TIMEOUT_SECONDS = 5


class BackendError(Exception):
    """Raised when the backend cannot be reached or reports a problem."""


@dataclass(frozen=True)
class ChatReply:
    """The backend's answer to one message."""

    answer: str
    tools_used: list[str]
    sources: list[dict]  # each is {"source": "file.pdf", "page": 3}
    session_id: str


def _error_detail(response: httpx.Response) -> str:
    """Pull the human-readable reason out of an error reply."""
    try:
        detail = response.json().get("detail")
    except ValueError:  # the reply was not JSON
        detail = None
    return detail if isinstance(detail, str) else f"HTTP {response.status_code}"


def check_health(base_url: str, client: httpx.Client | None = None) -> int:
    """Check the backend is running. Returns the knowledge base chunk count.

    Raises:
        BackendError: if the backend is not reachable or not healthy.
    """
    http = client or httpx
    try:
        response = http.get(f"{base_url}/health", timeout=HEALTH_TIMEOUT_SECONDS)
        response.raise_for_status()
        return int(response.json()["knowledge_base_chunks"])
    except httpx.HTTPError as exc:
        raise BackendError(f"The backend is not reachable at {base_url}.") from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise BackendError("The backend sent an unexpected health reply.") from exc


def send_message(
    base_url: str,
    message: str,
    session_id: str | None = None,
    client: httpx.Client | None = None,
) -> ChatReply:
    """Send one chat message to the backend and return its reply.

    Args:
        base_url: Where the backend runs, e.g. "http://127.0.0.1:8000".
        message: The user's question.
        session_id: The id from the previous reply, to continue a conversation.
        client: Optional HTTP client. Tests pass one with fake replies.

    Raises:
        BackendError: if the backend is unreachable, too slow, or returns an
            error. The message is safe to show to the user.
    """
    http = client or httpx
    payload = {"message": message, "session_id": session_id}
    try:
        response = http.post(
            f"{base_url}/chat", json=payload, timeout=CHAT_TIMEOUT_SECONDS
        )
    except httpx.TimeoutException as exc:
        raise BackendError("The assistant took too long to answer. Try again.") from exc
    except httpx.HTTPError as exc:
        raise BackendError(
            f"Could not reach the backend at {base_url}. Is the API server running?"
        ) from exc

    if response.status_code != 200:
        raise BackendError(_error_detail(response))

    try:
        data = response.json()
        return ChatReply(
            answer=data["answer"],
            tools_used=list(data["tools_used"]),
            sources=list(data["sources"]),
            session_id=data["session_id"],
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise BackendError("The backend sent an unexpected reply.") from exc
