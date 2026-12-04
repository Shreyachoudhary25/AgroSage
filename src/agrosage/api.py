"""The AgroSage web API, built with FastAPI.

This turns the agent into a web service: other programs (in Phase 7, the
Streamlit page) send it HTTP requests and get JSON back.

Start it with:  uvicorn agrosage.api:app
Then open:      http://127.0.0.1:8000/docs   (interactive documentation)

Endpoints:
    GET  /health  -> is the server running, and is a knowledge base loaded?
    POST /chat    -> send a message, get the agent's answer
"""

import threading
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agrosage.agent import AgroAgent
from agrosage.assistant import AssistantError
from agrosage.config import get_settings
from agrosage.tools import load_knowledge_tool

MAX_MESSAGE_LENGTH = 2000  # characters; rejects accidental huge inputs

# --- Request and response shapes -------------------------------------------
# Pydantic models describe the JSON the API accepts and returns. FastAPI uses
# them to validate requests automatically and to generate the /docs page.


class ChatRequest(BaseModel):
    """What a client sends to POST /chat."""

    message: str = Field(
        min_length=1,
        max_length=MAX_MESSAGE_LENGTH,
        description="The user's question.",
        examples=["Should I irrigate my tomatoes in Nashik this week?"],
    )
    session_id: str | None = Field(
        default=None,
        max_length=100,
        description=(
            "Identifies the conversation. Leave empty on the first message, "
            "then send back the session_id from the reply to continue it."
        ),
    )


class SourceOut(BaseModel):
    """One cited document page."""

    source: str
    page: int


class ChatResponse(BaseModel):
    """What POST /chat returns."""

    answer: str
    tools_used: list[str]
    sources: list[SourceOut]
    session_id: str


class HealthResponse(BaseModel):
    """What GET /health returns."""

    status: str
    knowledge_base_chunks: int


# --- The application --------------------------------------------------------


def create_app(agent: AgroAgent | None = None, knowledge_base_chunks: int = 0) -> FastAPI:
    """Build the FastAPI application.

    Args:
        agent: A ready-made agent. Tests pass a fake one. When omitted, the
            real agent is built once, when the server starts.
        knowledge_base_chunks: Reported by /health when `agent` is supplied.
    """
    # Things the endpoints share. Filled in at startup.
    state = {"agent": agent, "chunks": knowledge_base_chunks}

    # The agent keeps per-question notes (which excerpts it retrieved), so two
    # questions must not run at the same moment. The lock makes requests take
    # turns. That is fine for a small app; a busy service would instead create
    # one agent per request.
    agent_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """Runs once when the server starts (before `yield`) and once on exit."""
        if state["agent"] is None:
            # Raises ConfigError with a helpful message if the API key is
            # missing, which stops the server from starting half-configured.
            settings = get_settings()
            knowledge_tool = load_knowledge_tool()
            state["agent"] = AgroAgent(settings, knowledge_tool)
            state["chunks"] = knowledge_tool.chunk_count
        yield

    app = FastAPI(
        title="AgroSage API",
        description="AI-powered agricultural assistant using RAG and Agentic AI.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Check that the server is running."""
        return HealthResponse(status="ok", knowledge_base_chunks=state["chunks"])

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        """Send one message to the agent and return its answer."""
        message = request.message.strip()
        if not message:
            # 422 = the request was understood but its content is not usable.
            raise HTTPException(status_code=422, detail="Message must not be blank.")

        # A new conversation gets a random id; the client sends it back later.
        session_id = request.session_id or uuid.uuid4().hex

        try:
            with agent_lock:
                answer = state["agent"].ask(message, session_id=session_id)
        except AssistantError as exc:
            # 502 = this server is fine, but a service it depends on (Gemini)
            # failed. The client can show the message and let the user retry.
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return ChatResponse(
            answer=answer.text,
            tools_used=answer.tools_used,
            sources=[SourceOut(source=s.source, page=s.page) for s in answer.sources],
            session_id=session_id,
        )

    return app


# Uvicorn looks for this variable:  uvicorn agrosage.api:app
# Creating the app is cheap; the agent itself is built later, at startup.
app = create_app()
