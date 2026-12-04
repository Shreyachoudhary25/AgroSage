# AgroSage Project Guide

A step-by-step record of how AgroSage is built: what each technology is, why it
was chosen, what every file does, and the exact commands used. It is updated at
the end of every phase.

**Status:** All 7 phases complete.

## Contents

1. [What AgroSage is](#1-what-agrosage-is)
2. [Architecture](#2-architecture)
3. [Technologies and why each was chosen](#3-technologies-and-why-each-was-chosen)
4. [Project structure](#4-project-structure)
5. [Build log, phase by phase](#5-build-log-phase-by-phase)
6. [How to run everything](#6-how-to-run-everything)
7. [Design rules followed throughout](#7-design-rules-followed-throughout)
8. [Glossary](#8-glossary)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. What AgroSage is

AgroSage is an AI assistant for farming questions: crops, soil, irrigation,
fertilizers, weather, and farming practices.

It combines three ideas:

| Idea | Plain meaning | Status |
|---|---|---|
| **LLM chat** | A large language model (Gemini) writes the answers. | Done (Phase 2) |
| **RAG** | Before answering, look up relevant passages in your own PDFs and give them to the model, so answers are grounded in real documents and can cite them. | Done (Phase 3) |
| **Agentic AI** | The model decides by itself which tool to use (search the documents, check the weather) to answer a question. | Done (Phase 5) |

---

## 2. Architecture

### The finished system

```
 You (browser)
      |
      v
 Streamlit chat page        <- Phase 7: the user interface (ui.py)
      |  HTTP requests, sent by api_client.py
      v
 FastAPI backend            <- Phase 6: the web API (api.py)
      |
      v
 ADK agent (Gemini)         <- Phase 5: decides which tool to call
      |                 \
      v                  v
 Knowledge tool        Weather tool      <- Phase 3 (RAG) and Phase 4
 (FAISS + PDFs)        (weather API)
```

### The same system in more detail

There are two ways in: the terminal chat, and the web page (through the
API). Both use the same agent.

```
 You (terminal)          You (browser) --> ui.py (Streamlit) --> api_client.py
      |                        |
      v                        v  HTTP
 cli.py (chat loop)      api.py (FastAPI: POST /chat, GET /health)
      |                        |
      +-----------+------------+
                  |
                  v
 AgroAgent (agent.py) -- ADK Runner <--> Gemini API
      |                      |
      |   Gemini asks for a tool; ADK calls it and returns the result
      |                      |
      +----------------------+----------------------+
                             |                      |
                             v                      v
        search_farming_documents            get_weather_forecast
        (tools.py -> Retriever)             (tools.py -> weather.py)
                             |                      |
                             v                      v
        Embedder + FAISS index on disk        Open-Meteo API
                             ^
                             |  built once by
                         ingest.py  <--  PDFs in data/pdfs/
```

### How one question flows through the agent

Take *"Should I irrigate my tomatoes in Nashik this week?"*

1. `cli.py` passes the question to `AgroAgent.ask()`.
2. ADK sends Gemini the question, the instructions, and a description of both
   tools (their names, parameters, and docstrings).
3. Gemini replies not with an answer but with a **tool call**:
   `search_farming_documents(query="tomato irrigation")`.
4. ADK runs that Python function. Inside it, the question is embedded, FAISS
   finds the closest chunks, weak matches (score below 0.3) are dropped, and
   the rest are returned as numbered excerpts.
5. ADK sends the excerpts back to Gemini. Gemini asks for a second tool:
   `get_weather_forecast(place="Nashik")`. ADK runs it and returns the report.
6. Gemini now has everything and writes the final answer, citing documents
   like `[1]`.
7. `AgroAgent` collects the tool names and the cited sources and returns an
   `AgentAnswer`; the chat prints the answer, `[Tools used: ...]`, and Sources.

For a question such as *"What is loam soil?"* with no matching document, the
search tool returns `no_results` and Gemini answers from general knowledge,
saying so. You can always tell a document-backed answer from a general one.

---

## 3. Technologies and why each was chosen

| Technology | What it is | Why it is used here | Phase |
|---|---|---|---|
| **Python 3.11** | The programming language. | Widely supported by every AI library in this project. | 1 |
| **venv** | Python's built-in virtual environment tool. | Keeps this project's packages separate from the rest of the computer. | 1 |
| **pip + pyproject.toml** | Installer, and the standard project config file. | One file lists every dependency; one command installs them. | 1 |
| **Pytest** | Testing framework. | Simple `assert`-based tests; the standard choice. | 1 |
| **Git + GitHub** | Version control and remote hosting. | History of every change; backup; sharing. | 1 |
| **Google Gemini API** (`google-genai`) | Google's LLM, used through its official Python SDK. | Generates the answers. | 2 |
| **python-dotenv** | Loads `KEY=value` lines from a `.env` file. | Keeps the API key out of the code. | 2 |
| **PyPDF** (`pypdf`) | PDF reading library. | Extracts the text of each PDF page. Pure Python, no extra installs. | 3 |
| **Sentence Transformers** | Library of embedding models. | Turns text into vectors that capture meaning. Runs locally and free. | 3 |
| **FAISS** (`faiss-cpu`) | Vector similarity search library from Meta. | Finds the chunks closest in meaning to a question, locally, with no server. | 3 |
| **NumPy** | Numerical array library. | The array format both the embedder and FAISS use. | 3 |
| **Open-Meteo API** | A free weather web service. | Supplies current weather and forecasts. Needs no account or API key. | 4 |
| **httpx** | HTTP client library. | Sends the requests to Open-Meteo; has a built-in way to fake replies in tests. | 4 |
| **Google ADK** (`google-adk`) | Google's Agent Development Kit. | Runs the agent loop: lets Gemini choose tools, calls them, and keeps the conversation memory. | 5 |
| **FastAPI** | Web framework for building APIs. | Exposes the agent over HTTP, validates requests, and generates interactive docs. | 6 |
| **Uvicorn** | A web server for Python apps. | The program that actually listens on a port and runs the FastAPI app. | 6 |
| **Pydantic** | Data validation library (installed with FastAPI). | Describes the shape of request and response JSON. | 6 |
| **Streamlit** | Library for building web pages in pure Python. | The chat page in the browser, with no HTML or JavaScript to write. | 7 |

The embedding model is `sentence-transformers/all-MiniLM-L6-v2`: small (about
90 MB), fast on a normal CPU, and good enough for English document search.

---

## 4. Project structure

```
AgroSage/
├── src/agrosage/              Application code (an installable Python package)
│   ├── __init__.py            Marks the folder as a package; holds the version
│   ├── config.py              Settings: API key, model name, data folder paths
│   ├── tools.py               The agent's tools: document search and weather
│   ├── agent.py               AgroAgent: the ADK agent that chooses tools
│   ├── cli.py                 Terminal chat with the agent
│   ├── api.py                 FastAPI backend: /health and /chat
│   ├── api_client.py          HTTP client the page uses to call the backend
│   ├── ui.py                  Streamlit chat page
│   ├── ingest.py              Command that builds the knowledge base from PDFs
│   ├── weather.py             Weather lookup by place name (Open-Meteo)
│   └── rag/                   The RAG pipeline, one small file per step
│       ├── pdf_loader.py      Step 1: PDF -> text per page
│       ├── chunker.py         Step 2: page text -> overlapping chunks
│       ├── embedder.py        Step 3: text -> vectors
│       ├── vector_store.py    Step 4: FAISS index (add, search, save, load)
│       └── pipeline.py        Step 5: build_index and Retriever
├── tests/                     Pytest tests (one test file per module)
│   └── conftest.py            Shared test helpers: tiny PDF maker, fake embedder
├── docs/PROJECT_GUIDE.md      This document
├── data/                      Git-ignored. Created on your machine only:
│   ├── pdfs/                    your source PDFs
│   └── index/                   the generated FAISS index
├── pyproject.toml             Project metadata, dependencies, pytest settings
├── .env.example               Template of the secrets the app needs (committed)
├── .env                       Your real secrets (git-ignored, never committed)
├── .gitignore                 What Git must not track
└── README.md                  Short overview and quick start
```

**Why `src/agrosage/`?** Putting code under `src/` forces the tests to use the
*installed* package, which catches packaging mistakes early. It is the layout
recommended by the Python packaging guide.

---

## 5. Build log, phase by phase

### Phase 0: Repository setup

**Goal:** a clean Git repository in a safe location.

1. Inspected the workspace: empty folder with a `.git`, on branch `main`, with
   the GitHub remote `origin` configured.
2. Checked the remote with `git ls-remote`: it already had one commit
   (`README.md`), so the local repo was synchronized first
   (`git fetch`, then `git merge --ff-only origin/main`).
3. **Moved out of OneDrive.** The project was originally inside a
   OneDrive-synced folder. OneDrive syncing thousands of small files (`.venv`,
   `.git`) causes file locks and can corrupt a repository. The safe method was
   a fresh `git clone` into `C:\dev\AgroSage`, verified with `git fsck`,
   instead of moving the folder.

### Phase 1: Project scaffold

**Goal:** an installable, testable, empty Python project.

| File | Purpose |
|---|---|
| `pyproject.toml` | Names the package, requires Python 3.11+, lists dependencies, configures pytest. |
| `.gitignore` | Excludes `.env`, `.venv/`, caches, and `data/` from Git. |
| `.env.example` | Shows which secrets are needed, without containing any. |
| `src/agrosage/__init__.py` | Makes `agrosage` importable; defines `__version__`. |
| `tests/test_smoke.py` | Proves the package installs and imports. |

**Commands:**

```powershell
python -m venv .venv                 # create the virtual environment
.venv\Scripts\Activate.ps1           # activate it
python -m pip install -e ".[dev]"    # install the project + dev tools
pytest                               # run the tests
```

`-e` means *editable*: Python uses the source files directly, so code changes
take effect without reinstalling. `[dev]` adds the development-only tools
(pytest) listed under `[project.optional-dependencies]`.

### Phase 2: Gemini conversational assistant

**Goal:** chat with Gemini from the terminal, with the API key kept secret.

**Dependencies added:** `google-genai`, `python-dotenv`.

| File | What it contains |
|---|---|
| `config.py` | `Settings` (API key + model name), `get_settings()` which loads `.env` and raises `ConfigError` with a helpful message if the key is missing. |
| `assistant.py` (later removed) | A first, plain chat class, `AgroAssistant`: one Gemini chat session with a system instruction and an `ask()` method. |
| `cli.py` | The terminal chat loop. |

> **Note:** `assistant.py` was the stepping stone for this phase. Once the
> agent replaced it in Phase 5, nothing used it, so it was deleted in the
> final cleanup. The ideas below still apply; they now live in `agent.py`.

**Key ideas:**

- **System instruction:** a fixed message telling Gemini how to behave (act as
  a farming assistant, admit uncertainty). It applies to the whole chat.
- **Chat session:** Gemini itself is stateless. The SDK's chat object re-sends
  the conversation so far with each message, which is why follow-up questions
  work.
- **Secrets:** the key is read from the environment, never written in code.
  `.env` is git-ignored; `.env.example` documents what is needed.
- **Temporary failures and timeouts:** Gemini sometimes answers
  `503 high demand`. By default the SDK neither retries nor sets a time limit,
  so the code configures both when it creates the model (today in
  `build_agent()` in `agent.py`): up to 3 attempts with growing pauses
  (`HttpRetryOptions`), and a 30-second timeout per request so an unanswered
  request cannot freeze the chat. Using the SDK's own retry feature avoids
  writing a retry loop by hand. Any failure that remains ends up as a readable
  `AssistantError`.
- **Dependency injection for testing:** classes accept their outside
  dependency as an optional argument (a Gemini client then, the ADK `runner`
  now). Tests pass a fake, so they need no key, no internet, and cost nothing.

### Phase 3: RAG pipeline

**Goal:** answer from your own PDFs and show the sources.

**Dependencies added:** `pypdf`, `sentence-transformers`, `faiss-cpu`, `numpy`.

The pipeline has two halves.

**A. Ingestion (run once, and again when PDFs change):** `python -m agrosage.ingest`

| Step | Module | Function | What happens |
|---|---|---|---|
| 1 | `rag/pdf_loader.py` | `load_pdf()` | Reads each page's text. Returns `PageText(source, page, text)`. Unreadable or scanned PDFs raise `PdfError`. |
| 2 | `rag/chunker.py` | `split_text()`, `chunk_pages()` | Cuts each page into chunks of at most 1000 characters with 200 characters of overlap, breaking at spaces. Each `Chunk` remembers its file and page. |
| 3 | `rag/embedder.py` | `Embedder.embed()` | Converts each chunk to a 384-number vector, normalized to length 1. |
| 4 | `rag/vector_store.py` | `VectorStore.add()`, `.save()` | Stores vectors in a FAISS index and writes two files: `index.faiss` (vectors) and `chunks.json` (text + sources). |
| glue | `rag/pipeline.py` | `build_index()` | Runs steps 1 to 4 for every PDF in `data/pdfs/`, skipping bad files, and returns an `IngestReport`. |

**B. Retrieval (whenever the documents are searched):** `Retriever.search()`
in `rag/pipeline.py`

1. The question is embedded into a vector.
2. FAISS returns the top 4 closest chunks.
3. Chunks scoring under 0.3 are dropped as irrelevant.

Two small helpers in the same file turn results into citations:
`cited_numbers()` reads the citations in an answer (`[1]`, `[2, 3]`), and
`unique_sources()` lists each `(file, page)` once. Together they make sure
only the excerpts Gemini actually used are shown as sources.

> **Note:** in Phase 3 a class called `RagAssistant` did the whole job with a
> fixed recipe: always retrieve, paste the excerpts into a prompt, ask Gemini.
> From Phase 5 the agent decides when to search and calls the retriever through
> a tool, so `RagAssistant` was unused and was deleted in the final cleanup.

**Key ideas:**

- **Why chunks, not whole documents?** Search works best on small, focused
  pieces, and the model receives only what is relevant.
- **Why overlap?** A sentence cut at a chunk boundary still appears whole in
  the neighbouring chunk.
- **Why normalize vectors?** With length-1 vectors, FAISS's inner product
  equals cosine similarity, a 0-to-1 "how similar in meaning" score.
- **Why two files on disk?** FAISS stores only numbers. Position N in the
  index corresponds to entry N in `chunks.json`, which holds the readable text.
- **Why a minimum score?** FAISS always returns its closest matches, even for
  an unrelated question. The threshold prevents irrelevant "sources".
- **Chunks never cross pages.** This keeps page citations exact and the code
  simple; the cost is a possible break where a page ends.

**Design choices kept deliberately simple:**

- The index is rebuilt from scratch on every ingest (no incremental updates).
- Search is exact (`IndexFlatIP`), which is fast enough for thousands of chunks.
- Scanned (image-only) PDFs are skipped; OCR is out of scope.

### Phase 4: Weather integration

**Goal:** get current weather and a short forecast for a place name.

**Dependency added:** `httpx`. **Service:** Open-Meteo (free, no API key).

Everything is in one file, `weather.py`. A lookup takes two web requests:

```
"Pune" --(1. geocoding API)--> latitude 18.52, longitude 73.86
       --(2. forecast API)---> current weather + daily forecast
```

| Function / class | What it does |
|---|---|
| `find_location(place, client)` | Request 1. Turns a place name into a `Location` (name, region, country, coordinates). Unknown names raise `WeatherError`. |
| `get_weather(place, days=3)` | Runs both requests and returns a `WeatherReport`: conditions now plus a `DailyForecast` per day (1 to 7 days). |
| `_get_json(client, url, params)` | Makes one request with a 15-second timeout and converts every failure (timeout, no network, HTTP error, bad JSON) into a `WeatherError`. |
| `describe_code(code)` | Open-Meteo reports the sky as a number (WMO code, e.g. `63`). This turns it into words ("Rain") using the `WEATHER_CODES` table. |
| `format_report(report)` | Renders a report as readable text. Used by the terminal command now and by the agent's weather tool in Phase 5. |
| `main()` | The command `python -m agrosage.weather <place>`. |

**Key ideas:**

- **Why two requests?** Forecast services work with coordinates, not names,
  so the name must be converted first. This is called *geocoding*.
- **`timezone=auto`** makes the service return dates in the place's own
  timezone, so "today" means today for the farmer there.
- **Testing without the internet:** `get_weather` accepts an optional HTTP
  client. Tests pass one built on `httpx.MockTransport`, where a small function
  plays the server and returns saved copies of real replies.
- **No secrets:** Open-Meteo needs no key, so nothing was added to `.env`.

### Phase 5: The agent (Google ADK)

**Goal:** let Gemini decide when to search the documents and when to check
the weather, instead of our code deciding.

**Dependency added:** `google-adk`.

**What changed in thinking.** In Phase 3 our code followed a fixed recipe:
always search, then ask Gemini. An agent reverses control: we describe the
available tools and Gemini picks, per question, none, one, or several.

| File | What it contains |
|---|---|
| `tools.py` | `KnowledgeTool.search_farming_documents(query)` returns numbered excerpts from the PDFs. `get_weather_forecast(place, days)` returns the weather report text plus today's date. Both return a dict with a `status`, and report problems instead of raising errors. |
| `agent.py` | `AGENT_INSTRUCTION` (the rules the agent follows), `build_agent()` (creates the ADK `Agent`: model + instruction + tools), `AgroAgent` (wraps ADK's event stream behind one `ask()` method), `AgentAnswer` (text, tools used, sources). |
| `rag/pipeline.py` | New `Retriever` class: the search half of RAG on its own, used by the agent's document-search tool. |
| `cli.py` | Now chats with `AgroAgent` and prints which tools were used. |

**The four ADK building blocks:**

| ADK piece | Role |
|---|---|
| `Agent` | A model plus instructions plus a list of tools. |
| `Runner` | Runs the loop: model, tool call, tool result, model, ... until a final answer. |
| `Session` | The conversation memory. Messages with the same `session_id` share history. |
| `Event` | One step of the loop: a tool call, a tool result, or the final reply. |

**Key ideas:**

- **A tool is just a Python function.** ADK reads its name, parameters, type
  hints, and docstring and describes them to Gemini. The docstring is
  therefore written *for the model*: it is how Gemini knows when to use the tool.
- **Gemini never runs code.** It only replies "call this function with these
  arguments". ADK does the calling and feeds the result back.
- **Tools return errors as data.** `{"status": "error", "message": ...}` lets
  the agent explain a problem to the user (for example an unknown place)
  rather than crashing the conversation.
- **Why `KnowledgeTool` is a class.** It must hold the retriever and remember
  which excerpts it returned during the current question, so that
  `AgroAgent` can list exactly the sources the answer cites.
- **The model does not know today's date.** The weather tool includes
  `"today"` in its result so the agent can tell "today" from "tomorrow".
  This was found in live testing: without it, the agent mislabelled the days.
- **Testing an agent without Gemini.** `AgroAgent` accepts an optional
  `runner`. Tests pass a fake runner that replays prepared events, which
  checks our logic (collecting tool names, picking sources) offline.

**Changes made after live testing:**

- The default model changed from `gemini-3.8-flash` to
  `gemini-3.5-flash-lite`. The larger model was repeatedly overloaded
  (`503 high demand`) and an agent makes several model calls per question, so
  delays multiply. Flash-Lite answered every test question in 2 to 15 seconds
  and chose the right tools. Set `GEMINI_MODEL` in `.env` to switch back.
- The request timeout was lowered to 30 seconds and attempts to 3, so a
  struggling model fails with a clear message in about a minute and a half
  per request instead of stalling for many minutes.

### Final cleanup

After Phase 7 the code was trimmed to what the finished app uses:

- **Removed unused code:** `assistant.py` (the Phase 2 plain-chat class) and
  `RagAssistant`, `build_prompt()`, and `RagAnswer` (the Phase 3 manual RAG
  flow), together with their tests. The agent replaced both.
- **Moved three small items** that the agent still needed from
  `assistant.py` into `agent.py`: `AssistantError`, `REQUEST_TIMEOUT_SECONDS`,
  and `MAX_ATTEMPTS`.
- **Removed all `#` comments** from the Python files. The `"""docstrings"""`
  at the top of each file, class, and function remain, and this guide holds
  the explanations the comments used to give.

### Phase 6: FastAPI backend

**Goal:** make the agent available as a web service, so a separate program
(the Streamlit page in Phase 7) can use it.

**Dependencies added:** `fastapi`, `uvicorn`.

**Why a backend at all?** It separates the "brain" (agent, documents, API
key) from the "face" (the chat page). The key stays on the server, and any
front end, such as a web page or a mobile app, can talk to the same API.

| Endpoint | Request | Response |
|---|---|---|
| `GET /health` | none | `{"status": "ok", "knowledge_base_chunks": 0}` |
| `POST /chat` | `{"message": "...", "session_id": "..."}` (session id optional) | `{"answer": "...", "tools_used": [...], "sources": [{"source": "...", "page": 1}], "session_id": "..."}` |

| In `api.py` | What it does |
|---|---|
| `ChatRequest`, `ChatResponse`, `SourceOut`, `HealthResponse` | Pydantic models: the exact shape of the JSON going in and out. |
| `create_app(agent=None)` | Builds the FastAPI app. Tests pass a fake agent; the real server builds the real one. |
| `lifespan` | Runs once at startup: reads settings, loads the knowledge base, creates the agent. |
| `health()`, `chat()` | The two endpoint functions. |
| `app = create_app()` | The variable Uvicorn loads (`uvicorn agrosage.api:app`). |

Also in this phase, `load_knowledge_tool()` moved from `cli.py` into
`tools.py`, so the terminal chat and the API load the knowledge base with the
same code.

**Key ideas:**

- **Validation for free.** Because `ChatRequest` says `message` is 1 to 2000
  characters, FastAPI rejects anything else with HTTP 422 before our code
  runs. A message of only spaces is rejected the same way by a manual check.
- **HTTP status codes used:** `200` success; `422` the request is invalid;
  `502` our server is fine but Gemini failed (the reason is in `detail`).
- **Sessions over HTTP.** HTTP requests are independent, so the server cannot
  know two requests belong together. The first reply returns a random
  `session_id`; the client sends it back to continue the conversation.
- **Build the agent once.** Loading the embedding model takes seconds, so it
  happens in `lifespan` at startup, not on every request. If the API key is
  missing, the server refuses to start and prints why.
- **One question at a time.** The agent notes which excerpts it retrieved for
  the current question, so a lock makes concurrent requests take turns. This
  is simple and correct for a small app; a busy service would create one
  agent per request instead.
- **Interactive docs.** FastAPI generates <http://127.0.0.1:8000/docs> from
  the models and docstrings. You can send test requests from that page.
- **Testing without a server.** `TestClient` calls the app in memory, with a
  fake agent, so the API tests are instant and offline.

**Command:**

```powershell
uvicorn agrosage.api:app
```

`agrosage.api:app` means "in the module `agrosage.api`, use the variable
`app`". Add `--reload` while developing to restart automatically on code
changes.

### Phase 7: Streamlit chat page

**Goal:** a chat page in the browser that talks to the FastAPI backend.

**Dependency added:** `streamlit`.

| File | What it contains |
|---|---|
| `api_client.py` | `check_health()` and `send_message()`: the only code that knows how to call the backend over HTTP. Every failure (backend down, slow, error reply) becomes a `BackendError` with a message that is safe to show. Returns a `ChatReply`. |
| `ui.py` | The page itself: sidebar with backend status and a "New conversation" button, the chat history, the input box, and under each answer the tools used and an expandable Sources list. |

**How Streamlit works (the one idea to remember).** The whole `ui.py` script
runs again from top to bottom every time you do something on the page.
Ordinary variables are therefore forgotten between interactions. Anything
that must last is stored in `st.session_state`, which survives reruns:

| Stored in `st.session_state` | Why |
|---|---|
| `messages` | The chat history to redraw on every rerun. |
| `session_id` | The conversation id from the backend, sent with each new message so the agent remembers the conversation. |

**What happens when you send a message:**

1. Streamlit reruns `ui.py`; `st.chat_input` returns your text.
2. The message is added to `messages` and drawn.
3. `api_client.send_message()` POSTs it to `http://127.0.0.1:8000/chat`,
   with the current `session_id`, while a "Thinking..." spinner shows.
4. The backend runs the agent and replies with JSON.
5. The page draws the answer, the tool labels, and the sources, then saves
   the reply to `messages` and remembers the returned `session_id`.

**Key ideas:**

- **The page holds no AI logic.** It never imports the agent or sees the API
  key. It only sends HTTP requests, which is exactly what any other front end
  would do.
- **Two programs, two terminals.** The backend (`uvicorn`) and the page
  (`streamlit`) are separate processes. The page shows a clear message, and
  disables the input box, when the backend is not running.
- **Why a separate `api_client.py`?** It keeps HTTP details out of the page,
  and it can be tested with a fake backend and no browser.
- **Errors are shown, not saved.** A failed answer appears as an error box
  but is not added to the history, so retrying starts clean.
- **Testing a web page without a browser.** Streamlit's `AppTest` runs the
  script in memory. The tests type into the chat box, click the button, and
  read what was drawn, with the backend replaced by fakes.

**Commands (two terminals):**

```powershell
uvicorn agrosage.api:app
```

```powershell
streamlit run src\agrosage\ui.py
```

### Possible next steps

The planned phases are complete. Ideas for extending the project:

- Upload PDFs from the web page instead of copying them into `data\pdfs\`.
- Keep conversations after a restart (a database instead of memory).
- Show answers word by word as they are generated (streaming).
- Add OCR so scanned PDFs can be indexed.
- Add login and rate limiting before exposing the API beyond your own machine.

---

## 6. How to run everything

Run all commands from the project folder (`C:\dev\AgroSage`) with the
virtual environment activated.

```powershell
.venv\Scripts\Activate.ps1
```

**Run the tests** (no API key or internet needed):

```powershell
pytest
```

**Build the knowledge base.** Copy your PDFs into `data\pdfs\`, then:

```powershell
python -m agrosage.ingest
```

**Chat:**

```powershell
python -m agrosage.cli
```

**Start the web app.** Terminal 1, the backend
(API docs at <http://127.0.0.1:8000/docs>):

```powershell
uvicorn agrosage.api:app
```

Terminal 2, the chat page (opens <http://localhost:8501>):

```powershell
streamlit run src\agrosage\ui.py
```

**Look up the weather:**

```powershell
python -m agrosage.weather Pune
```

---

## 7. Design rules followed throughout

- **Incremental:** one phase at a time; dependencies are installed only when a
  phase needs them.
- **No secrets in code:** keys live in `.env`, which Git ignores.
- **Small modules:** each file does one job and can be read on its own.
- **Errors are explained:** each area has its own exception
  (`ConfigError`, `AssistantError`, `PdfError`, `VectorStoreError`, `RagError`,
  `WeatherError`, `BackendError`)
  with a message that says what to do.
- **Tests never call real services:** Gemini and the embedding model are
  replaced by small fakes, so tests are fast, free, and repeatable.
- **Nothing is pushed to GitHub without explicit approval.**

---

## 8. Glossary

| Term | Meaning |
|---|---|
| **LLM** | Large Language Model: an AI that generates text (here, Gemini). |
| **API key** | A secret string that identifies you to a web service. |
| **Environment variable** | A named value the operating system gives to a program, e.g. `GOOGLE_API_KEY`. |
| **Virtual environment** | A private folder (`.venv`) of Python packages for one project. |
| **RAG** | Retrieval-Augmented Generation: retrieve relevant text first, then let the LLM answer using it. |
| **Chunk** | A small piece of a document, sized for searching. |
| **Embedding / vector** | A list of numbers representing the meaning of a text. |
| **Cosine similarity** | A score for how close two vectors point; near 1 means similar meaning. |
| **Vector store / index** | A structure that stores vectors and finds the nearest ones quickly (here, FAISS). |
| **Geocoding** | Converting a place name into latitude and longitude. |
| **WMO weather code** | A standard number describing sky conditions (0 = clear, 63 = rain, 95 = thunderstorm). |
| **Top-k** | The k best search results (here k = 4). |
| **Prompt** | The full text sent to the LLM. |
| **System instruction** | A standing instruction that sets the LLM's role. |
| **Agent** | An LLM that can decide to call tools (functions) to complete a task. |
| **API / endpoint** | A program's interface for other programs; an endpoint is one address in it, such as `POST /chat`. |
| **HTTP status code** | A number in every web reply saying how it went: 200 OK, 422 invalid request, 502 upstream service failed. |
| **JSON** | The text format used to send structured data over HTTP. |
| **Session state** | Streamlit's storage for values that must survive the script rerunning (`st.session_state`). |
| **Rerun** | Streamlit executing the page script again from the top after each interaction. |
| **Backend / frontend** | The backend does the work on the server; the frontend is what the user sees. |
| **Tool / function calling** | The model asks the program to run a named function with arguments, then uses the result in its answer. |
| **Session** | The stored history of one conversation, which lets the agent understand follow-up questions. |
| **Fixture** | A reusable helper that pytest passes into tests. |
| **Fake / mock** | A simple stand-in for a real service, used in tests. |

---

## 9. Troubleshooting

| Problem | Likely cause and fix |
|---|---|
| `GOOGLE_API_KEY is not set` | `.env` is missing, the key line is blank, or the file was not saved. Open `.env` in the project folder, paste the key right after `GOOGLE_API_KEY=`, and save. |
| `The agent could not answer: 503 ... high demand` | The chosen Gemini model is overloaded. Ask again shortly, or leave `GEMINI_MODEL` blank in `.env` to use the default fast model. |
| `Gemini API request failed: 404 ...` | The model name is not available to your key. Set `GEMINI_MODEL` in `.env` to a model listed at <https://ai.google.dev/gemini-api/docs/models>. |
| `Gemini API request failed: 429 ...` | Rate limit or quota reached. Wait and retry. |
| `Gemini API request failed: 503 ... high demand` | Google's servers are busy and the SDK's automatic retries ran out. Wait a minute and ask again, or set `GEMINI_MODEL` to a different model. |
| `Could not reach Gemini: ...` | No reply within 30 seconds, or no internet connection. Check the connection and ask again. |
| `Activate.ps1 cannot be loaded` | PowerShell's execution policy blocks scripts. Either run tools directly, e.g. `.venv\Scripts\python.exe -m pytest`, or allow local scripts for your user with `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. |
| `No PDF files found in data\pdfs` | Put at least one `.pdf` in that folder, and run the command from the project folder. |
| `... has no extractable text` | The PDF is scanned images. It needs OCR, which this project does not do. |
| Chat says `No knowledge base found` | Run `python -m agrosage.ingest` first. |
| `No place called '...' was found` | The geocoding service does not know that name. Check the spelling or try the nearest larger town. |
| `uvicorn` is not recognized | The virtual environment is not activated. Activate it, or run `.venv\Scripts\uvicorn.exe agrosage.api:app`. |
| Server fails to start with `GOOGLE_API_KEY is not set` | Same fix as above: add the key to `.env`. Run the server from the project folder so `.env` is found. |
| `address already in use` / port 8000 busy | Another program (or an earlier server) is using the port. Stop it, or choose another: `uvicorn agrosage.api:app --port 8001`. |
| Page says `The backend is not reachable` | The API server is not running. Start `uvicorn agrosage.api:app` in another terminal, then reload the page. |
| Page was open before documents were ingested | The backend loads the knowledge base only at startup. Stop and restart `uvicorn` after running the ingest command. |
| Streamlit asks for an email on first run | Press Enter to skip; it is optional. |
| First ingest is slow | The embedding model is being downloaded (about 90 MB). Later runs use the cached copy. |
