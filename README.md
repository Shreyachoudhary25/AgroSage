# AgroSage

AI-powered agricultural assistant using RAG and Agentic AI.

AgroSage answers questions about crops, soil, irrigation, fertilizers, weather,
and farming practices, backing its answers with sources from ingested PDFs.

For a detailed, step-by-step explanation of how the project is built, see
[docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md).

## Tech stack

| Part | Choice |
|---|---|
| LLM | Google Gemini API |
| Agent framework | Google ADK |
| Embeddings | Sentence Transformers |
| Vector store | FAISS (local) |
| PDF processing | PyPDF |
| Weather data | Open-Meteo API (via httpx) |
| Backend | FastAPI |
| Frontend | Streamlit |
| Testing | Pytest |
| Python | 3.11 |

## Roadmap

The project is built phase by phase; dependencies are added only when a phase needs them.

- [x] **Phase 1** – Project scaffold (package, virtual environment, tests)
- [x] **Phase 2** – Gemini conversational assistant (terminal chat)
- [x] **Phase 3** – RAG pipeline (PDF ingestion, chunking, embeddings, FAISS, sourced answers)
- [x] **Phase 4** – Weather API integration (Open-Meteo)
- [x] **Phase 5** – Agent with Google ADK (knowledge retrieval and weather tools)
- [x] **Phase 6** – FastAPI backend
- [x] **Phase 7** – Streamlit chat interface

## Project structure

```
AgroSage/
├── src/agrosage/      # Application code (the installable Python package)
│   ├── config.py      # Reads settings and secrets from .env / environment
│   ├── assistant.py   # AgroAssistant: plain Gemini chat (no tools)
│   ├── tools.py       # The agent's tools: document search and weather
│   ├── agent.py       # AgroAgent: the Google ADK agent that chooses tools
│   ├── cli.py         # Terminal chat with the agent
│   ├── api.py         # FastAPI backend: /health and /chat endpoints
│   ├── api_client.py  # Small HTTP client the web page uses to call the backend
│   ├── ui.py          # Streamlit chat page
│   ├── ingest.py      # Builds the knowledge base from PDFs
│   ├── weather.py     # Weather lookup by place name (Open-Meteo, no key needed)
│   └── rag/           # RAG steps: pdf_loader, chunker, embedder, vector_store, pipeline
├── tests/             # Pytest tests (use fakes: no API key or model download needed)
├── docs/              # PROJECT_GUIDE.md: detailed build log and explanations
├── data/              # Git-ignored: your PDFs (pdfs/) and the FAISS index (index/)
├── pyproject.toml     # Project metadata, dependencies, tool settings
├── .env.example       # Template listing the secrets the app needs
└── .gitignore         # Files Git must not track (.env, .venv, caches, data)
```

## Setup (Windows PowerShell)

Requires Python 3.11.

```powershell
# 1. Create an isolated environment for this project's packages
python -m venv .venv

# 2. Activate it (your prompt will show "(.venv)")
.venv\Scripts\Activate.ps1

# 3. Install AgroSage in editable mode, plus the development tools
python -m pip install -e ".[dev]"

# 4. Create your local secrets file, then fill in the values
Copy-Item .env.example .env
```

Never commit `.env`; it holds your API keys and is git-ignored.

### Configuration

| Variable | Required | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | Yes | Gemini API key. Create one at <https://aistudio.google.com/apikey>. |
| `GEMINI_MODEL` | No | Gemini model to use. Defaults to `gemini-3.5-flash-lite`. |

## Chatting with the assistant

With the environment activated and `GOOGLE_API_KEY` set in `.env`:

```powershell
python -m agrosage.cli
```

The chat talks to an AI agent that decides, for each question, whether to
search your documents, look up the weather, do both, or answer directly:

```
You: Should I irrigate my tomatoes in Nashik this week?
AgroSage: ...
[Tools used: search_farming_documents, get_weather_forecast]
```

Follow-up questions work because the agent remembers the conversation. Type
`exit` to quit.

## Adding your own documents (RAG)

Copy PDF files into `data\pdfs\`, then build the knowledge base:

```powershell
python -m agrosage.ingest
```

The first run downloads the embedding model (about 90 MB). Run the command
again whenever you add, remove, or change PDFs.

After that, the agent in `python -m agrosage.cli` searches your documents when
a question calls for it and lists the sources (file name and page) it cited.

## Running the web app

The app has two parts, each started in its own terminal (activate the
environment in both).

**Terminal 1: the backend**

```powershell
uvicorn agrosage.api:app
```

**Terminal 2: the chat page**

```powershell
streamlit run src\agrosage\ui.py
```

Streamlit opens <http://localhost:8501> in your browser. Ask a question; under
each answer the page shows whether the agent searched your documents or
checked the weather, and lists any sources it cited. "New conversation" in the
sidebar starts over. Press `Ctrl+C` in each terminal to stop.

If the backend runs somewhere other than `http://127.0.0.1:8000`, set the
`AGROSAGE_API_URL` environment variable before starting the page.

## Using the web API directly

Start the backend server:

```powershell
uvicorn agrosage.api:app
```

Then open <http://127.0.0.1:8000/docs> in a browser. That page lists the
endpoints and lets you try them without writing any code. Press `Ctrl+C` in
the terminal to stop the server.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Confirms the server is running and reports the knowledge base size. |
| `POST /chat` | Sends a message to the agent. Body: `{"message": "...", "session_id": "..."}`. |

`session_id` is optional. The reply includes one; send it back with the next
message to continue the same conversation.

Example from PowerShell:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chat -ContentType "application/json" -Body '{"message": "What is the weather in Pune today?"}'
```

## Weather lookup

Current weather and a 3-day forecast for any place, using the free
[Open-Meteo](https://open-meteo.com/) service (no API key needed):

```powershell
python -m agrosage.weather Pune
```

## Documentation

[docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) explains the architecture, every
technology and file, and the step-by-step build procedure for each phase.

## Running tests

```powershell
pytest
```
