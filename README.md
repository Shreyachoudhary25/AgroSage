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
- [ ] **Phase 5** – Agent with Google ADK (knowledge retrieval and weather tools)
- [ ] **Phase 6** – FastAPI backend
- [ ] **Phase 7** – Streamlit chat interface

## Project structure

```
AgroSage/
├── src/agrosage/      # Application code (the installable Python package)
│   ├── config.py      # Reads settings and secrets from .env / environment
│   ├── assistant.py   # AgroAssistant: the Gemini chat assistant
│   ├── cli.py         # Terminal chat (uses the knowledge base when one exists)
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
| `GEMINI_MODEL` | No | Gemini model to use. Defaults to `gemini-3.8-flash`. |

## Chatting with the assistant

With the environment activated and `GOOGLE_API_KEY` set in `.env`:

```powershell
python -m agrosage.cli
```

Ask farming questions; follow-up questions work because the chat remembers the
conversation. Type `exit` to quit.

## Adding your own documents (RAG)

Copy PDF files into `data\pdfs\`, then build the knowledge base:

```powershell
python -m agrosage.ingest
```

The first run downloads the embedding model (about 90 MB). Run the command
again whenever you add, remove, or change PDFs.

After that, `python -m agrosage.cli` answers from your documents when they are
relevant and lists the sources (file name and page) under each answer.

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
