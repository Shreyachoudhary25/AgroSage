"""The AgroSage agent, built with Google's Agent Development Kit (ADK).

Until now our own code decided what happens: "always search the documents,
then ask Gemini". An agent turns that around. We give Gemini a set of tools
and it decides, question by question, whether to search the documents, check
the weather, do both, or just answer.

The pieces ADK provides:
    Agent    = a model + instructions + tools
    Runner   = runs the loop: model -> tool call -> tool result -> model -> ...
    Session  = the conversation memory, so follow-up questions work
    Event    = one step in that loop (a tool call, a tool result, a reply)
"""

from dataclasses import dataclass

from google.adk.agents import Agent
from google.adk.models import Gemini
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agrosage.assistant import MAX_ATTEMPTS, REQUEST_TIMEOUT_SECONDS, AssistantError
from agrosage.config import Settings
from agrosage.rag.pipeline import Source, cited_numbers, unique_sources
from agrosage.tools import KnowledgeTool, get_weather_forecast

APP_NAME = "agrosage"
USER_ID = "local-user"  # one user for now; the web app can pass real ids later

AGENT_INSTRUCTION = (
    "You are AgroSage, a helpful agricultural assistant. You answer questions "
    "about crops, soil, irrigation, fertilizers, weather, and farming practices "
    "in clear, practical, simple language.\n\n"
    "How to work:\n"
    "- For farming questions, first call search_farming_documents. If it "
    "returns excerpts, base your answer on them and cite the ones you use by "
    "number, like [1] or [2]. Only document excerpts are cited this way; "
    "never put tool names or weather data in square brackets.\n"
    "- If the search returns no results, answer from your general knowledge "
    "and say that the answer is not from the user's documents.\n"
    "- For weather questions, call get_weather_forecast. If the user did not "
    "name a place, ask which place they mean. The result includes today's "
    "date; use it to work out which forecast day is 'today' or 'tomorrow'.\n"
    "- When a question needs both (for example, whether to irrigate this "
    "week), use both tools and combine the results.\n"
    "- If a tool reports an error, tell the user plainly what went wrong.\n"
    "- If a question is outside agriculture, say politely that you focus on "
    "farming topics.\n"
    "- If you are unsure, say so, and suggest consulting a local agricultural "
    "expert for decisions that depend on local conditions."
)


@dataclass(frozen=True)
class AgentAnswer:
    """The agent's reply, plus what it did to produce it."""

    text: str
    tools_used: list[str]  # names of the tools called, in order
    sources: list[Source]  # document pages the answer cites (may be empty)


def build_agent(settings: Settings, knowledge_tool: KnowledgeTool) -> Agent:
    """Create the ADK agent: Gemini + instructions + our two tools."""
    model = Gemini(
        model=settings.gemini_model,
        # Retry temporary failures such as "503 high demand".
        retry_options=types.HttpRetryOptions(attempts=MAX_ATTEMPTS),
        # Extra options passed to the underlying Gemini client: the API key
        # from our settings, and a timeout so a request can never hang forever.
        client_kwargs={
            "api_key": settings.google_api_key,
            "http_options": types.HttpOptions(timeout=REQUEST_TIMEOUT_SECONDS * 1000),
        },
    )
    return Agent(
        name=APP_NAME,
        description="Answers farming questions using documents and weather data.",
        model=model,
        instruction=AGENT_INSTRUCTION,
        tools=[knowledge_tool.search_farming_documents, get_weather_forecast],
    )


class AgroAgent:
    """A simple, synchronous wrapper around the ADK agent.

    ADK itself is event-based: running the agent produces a stream of events.
    This class hides that behind one method, ask(), which returns an
    AgentAnswer.
    """

    def __init__(
        self,
        settings: Settings,
        knowledge_tool: KnowledgeTool | None = None,
        runner=None,
    ):
        """Create the agent.

        Args:
            settings: API key and model name (see agrosage.config).
            knowledge_tool: The document-search tool. Defaults to one with no
                knowledge base, which simply reports "no results".
            runner: Optional ready-made runner. Tests pass a fake one so they
                run without calling Gemini.
        """
        self._knowledge_tool = knowledge_tool or KnowledgeTool(retriever=None)
        self._runner = runner or Runner(
            app_name=APP_NAME,
            agent=build_agent(settings, self._knowledge_tool),
            # Keeps conversations in memory; they are lost when the program exits.
            session_service=InMemorySessionService(),
            auto_create_session=True,
        )

    def ask(self, question: str, session_id: str = "default") -> AgentAnswer:
        """Send one message to the agent and return its final answer.

        Args:
            question: The user's message.
            session_id: Identifies the conversation. Messages sharing an id
                share memory; a new id starts a fresh conversation.

        Raises:
            ValueError: if the question is empty.
            AssistantError: if the agent fails or produces no answer.
        """
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")

        self._knowledge_tool.reset()
        message = types.Content(role="user", parts=[types.Part(text=question)])

        tools_used = []
        text = ""
        try:
            for event in self._runner.run(
                user_id=USER_ID, session_id=session_id, new_message=message
            ):
                # Events arrive in order: tool calls, tool results, then the reply.
                for call in event.get_function_calls():
                    tools_used.append(call.name)
                if event.is_final_response() and event.content and event.content.parts:
                    text = "".join(part.text or "" for part in event.content.parts)
        except Exception as exc:
            # ADK can raise errors from Gemini, the network, or a tool. At this
            # boundary we turn all of them into one readable error.
            raise AssistantError(f"The agent could not answer: {exc}") from exc

        if not text.strip():
            raise AssistantError("The agent returned an empty response.")

        # Keep only the excerpts the answer cites; if none are cited but
        # documents were searched, list everything that was retrieved.
        retrieved = self._knowledge_tool.retrieved
        cited = cited_numbers(text)
        used = [r for n, r in enumerate(retrieved, start=1) if n in cited]
        if not used and not cited:
            used = retrieved
        return AgentAnswer(
            text=text.strip(), tools_used=tools_used, sources=unique_sources(used)
        )
