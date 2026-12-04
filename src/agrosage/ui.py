"""The AgroSage chat page, built with Streamlit.

Start the backend first:   uvicorn agrosage.api:app
Then start this page:      streamlit run src/agrosage/ui.py

How Streamlit works: this whole file runs from top to bottom every time you
interact with the page (send a message, click a button). Anything that must
survive between runs, such as the chat history, is kept in st.session_state.
"""

import os

import streamlit as st

from agrosage import api_client
from agrosage.api_client import BackendError

# Where the FastAPI backend runs. Override with the AGROSAGE_API_URL
# environment variable if you start the backend on another port or machine.
API_URL = os.environ.get("AGROSAGE_API_URL", "http://127.0.0.1:8000").rstrip("/")

# Friendly names for the agent's tools, shown under each answer.
TOOL_LABELS = {
    "search_farming_documents": "Searched your documents",
    "get_weather_forecast": "Checked the weather",
}

st.set_page_config(page_title="AgroSage", page_icon="🌾")

# --- State that survives reruns ---------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role", "content", "tools", "sources"}
if "session_id" not in st.session_state:
    st.session_state.session_id = None  # set by the backend's first reply


def show_details(tools: list[str], sources: list[dict]) -> None:
    """Under an answer, show which tools were used and which pages were cited."""
    if tools:
        labels = dict.fromkeys(TOOL_LABELS.get(tool, tool) for tool in tools)
        st.caption(" · ".join(labels))
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for source in sources:
                st.markdown(f"- {source['source']}, page {source['page']}")


# --- Sidebar: backend status and controls -----------------------------------
with st.sidebar:
    st.header("AgroSage")
    try:
        chunks = api_client.check_health(API_URL)
    except BackendError as exc:
        backend_ok = False
        st.error(str(exc))
        st.markdown("Start it in another terminal:")
        st.code("uvicorn agrosage.api:app", language="powershell")
    else:
        backend_ok = True
        st.success("Backend connected")
        if chunks:
            st.caption(f"Knowledge base: {chunks} chunks")
        else:
            st.caption("No documents loaded. Answers use general knowledge and weather.")

    if st.button("New conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session_id = None
        st.rerun()

# --- Main area: the conversation ---------------------------------------------
st.title("🌾 AgroSage")
st.caption("Ask about crops, soil, irrigation, fertilizers, weather, and farming practices.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_details(message.get("tools", []), message.get("sources", []))

question = st.chat_input("Ask a farming question...", disabled=not backend_ok)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                reply = api_client.send_message(
                    API_URL, question, st.session_state.session_id
                )
        except BackendError as exc:
            # Shown once; not saved to the history, so a retry starts clean.
            st.error(f"Sorry, something went wrong: {exc}")
        else:
            st.session_state.session_id = reply.session_id
            st.markdown(reply.answer)
            show_details(reply.tools_used, reply.sources)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": reply.answer,
                    "tools": reply.tools_used,
                    "sources": reply.sources,
                }
            )
