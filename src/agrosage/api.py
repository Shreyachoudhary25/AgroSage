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

from agrosage.agent import AgroAgent, AssistantError
from agrosage.config import get_settings
from agrosage.tools import load_knowledge_tool

MAX_MESSAGE_LENGTH = 2000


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


def create_app(agent: AgroAgent | None = None, knowledge_base_chunks: int = 0) -> FastAPI:
    """Build the FastAPI application.

    Args:
        agent: A ready-made agent. Tests pass a fake one. When omitted, the
            real agent is built once, when the server starts.
        knowledge_base_chunks: Reported by /health when `agent` is supplied.
    """
    state = {"agent": agent, "chunks": knowledge_base_chunks}

    agent_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """Runs once when the server starts (before `yield`) and once on exit."""
        if state["agent"] is None:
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
            raise HTTPException(status_code=422, detail="Message must not be blank.")

        session_id = request.session_id or uuid.uuid4().hex

        try:
            with agent_lock:
                answer = state["agent"].ask(message, session_id=session_id)
        except AssistantError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return ChatResponse(
            answer=answer.text,
            tools_used=answer.tools_used,
            sources=[SourceOut(source=s.source, page=s.page) for s in answer.sources],
            session_id=session_id,
        )

    return app


app = create_app()
