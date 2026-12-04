"""The Gemini-powered conversational assistant.

AgroAssistant wraps one Gemini chat session. The chat session remembers the
conversation, so follow-up questions ("and for wheat?") work naturally.
"""

from google import genai
from google.genai import errors, types

from agrosage.config import Settings

# The system instruction tells Gemini what role to play in every reply.
SYSTEM_INSTRUCTION = (
    "You are AgroSage, a helpful agricultural assistant. You answer questions "
    "about crops, soil, irrigation, fertilizers, weather, and farming practices. "
    "Give clear, practical advice in simple language. If a question is outside "
    "agriculture, say politely that you focus on farming topics. If you are not "
    "sure about something, say so instead of guessing, and suggest consulting a "
    "local agricultural expert for decisions that depend on local conditions."
)

# Give up on a single request after this long. Without a timeout, a request
# that gets no reply would leave the chat frozen forever.
REQUEST_TIMEOUT_SECONDS = 30

# How many times the SDK tries a request when Gemini is temporarily busy
# (for example "503 high demand"). It pauses a little longer before each retry.
# Together with the timeout this caps one request at roughly 1.5 minutes.
MAX_ATTEMPTS = 3


class AssistantError(Exception):
    """Raised when the assistant cannot produce an answer."""


class AgroAssistant:
    """A chat assistant backed by the Gemini API."""

    def __init__(self, settings: Settings, client: genai.Client | None = None):
        """Start a new conversation.

        Args:
            settings: API key and model name (see agrosage.config).
            client: Optional ready-made Gemini client. Tests pass a fake one so
                they run without a network connection or a real API key.
        """
        self._client = client or genai.Client(
            api_key=settings.google_api_key,
            http_options=types.HttpOptions(
                # The SDK expects the timeout in milliseconds.
                timeout=REQUEST_TIMEOUT_SECONDS * 1000,
                # Ask the SDK to retry temporary failures (it does not by default).
                retry_options=types.HttpRetryOptions(attempts=MAX_ATTEMPTS),
            ),
        )
        self._chat = self._client.chats.create(
            model=settings.gemini_model,
            config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION),
        )

    def ask(self, question: str) -> str:
        """Send one message and return Gemini's reply as plain text.

        Temporary failures such as "503 high demand" are retried by the SDK
        (configured in __init__), so no retry loop is needed here.

        Raises:
            ValueError: if the question is empty.
            AssistantError: if the Gemini API call fails or returns no text.
        """
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")

        try:
            response = self._chat.send_message(question)
        except errors.APIError as exc:
            # Gemini answered with an error: bad API key, unknown model,
            # rate limit, or a server problem that outlasted the SDK's retries.
            raise AssistantError(f"Gemini API request failed: {exc}") from exc
        except Exception as exc:
            # No answer at all: timeout, no internet, DNS failure, and so on.
            # These come from the HTTP library, whose error types vary, so we
            # catch broadly here at the boundary with the outside world.
            raise AssistantError(f"Could not reach Gemini: {exc}") from exc

        # response.text is None when Gemini returns no text (e.g. a blocked reply).
        if not response.text:
            raise AssistantError("Gemini returned an empty response.")
        return response.text
