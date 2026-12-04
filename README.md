# AgroSage

AI-powered agricultural assistant using RAG and Agentic AI.

AgroSage answers questions about crops, soil, irrigation, fertilizers, weather,
and farming practices, backing its answers with sources from ingested PDFs.

## Tech stack

| Part | Choice |
|---|---|
| LLM | Google Gemini API |
| Agent framework | Google ADK |
| Embeddings | Sentence Transformers |
| Vector store | FAISS (local) |
| PDF processing | PyPDF |
| Backend | FastAPI |
| Frontend | Streamlit |
| Testing | Pytest |
| Python | 3.11 |

## Roadmap

The project is built phase by phase; dependencies are added only when a phase needs them.

- [x] **Phase 1** – Project scaffold (package, virtual environment, tests)
- [ ] **Phase 2** – Gemini conversational assistant
- [ ] **Phase 3** – RAG pipeline (PDF ingestion, chunking, embeddings, FAISS, sourced answers)
- [ ] **Phase 4** – Weather API integration
- [ ] **Phase 5** – Agent with Google ADK (knowledge retrieval and weather tools)
- [ ] **Phase 6** – FastAPI backend
- [ ] **Phase 7** – Streamlit chat interface

## Project structure

```
AgroSage/
├── src/agrosage/      # Application code (the installable Python package)
├── tests/             # Pytest tests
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

## Running tests

```powershell
pytest
```
