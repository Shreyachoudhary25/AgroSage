"""A simple terminal chat, for trying the assistant before the web UI exists.

Run it with:  python -m agrosage.cli

The chat talks to the AgroSage agent, which decides for each question whether
to search your documents, check the weather, or answer directly.
"""

from agrosage.agent import AgentAnswer, AgroAgent
from agrosage.assistant import AssistantError
from agrosage.config import INDEX_DIR, ConfigError, get_settings
from agrosage.rag.pipeline import Retriever
from agrosage.rag.vector_store import INDEX_FILE, VectorStore, VectorStoreError
from agrosage.tools import KnowledgeTool


def load_knowledge_tool() -> KnowledgeTool:
    """Build the document-search tool, with the knowledge base if one exists."""
    if not (INDEX_DIR / INDEX_FILE).is_file():
        print("No knowledge base found - document search is switched off.")
        print("(Add PDFs to data\\pdfs and run: python -m agrosage.ingest)")
        return KnowledgeTool(retriever=None)

    try:
        store = VectorStore.load(INDEX_DIR)
    except VectorStoreError as exc:
        print(f"Knowledge base could not be loaded ({exc}). Continuing without it.")
        return KnowledgeTool(retriever=None)

    # Imported here because loading the embedding model takes a few seconds,
    # and it is only needed when a knowledge base exists.
    from agrosage.rag.embedder import Embedder

    print(f"Loading knowledge base ({len(store)} chunks) ...")
    return KnowledgeTool(Retriever(store, Embedder()))


def format_answer(answer: AgentAnswer) -> str:
    """Turn an AgentAnswer into display text: reply, tools used, sources."""
    lines = [answer.text]
    if answer.tools_used:
        lines.append(f"\n[Tools used: {', '.join(answer.tools_used)}]")
    if answer.sources:
        lines.append("Sources:")
        lines.extend(f"  - {s.source}, page {s.page}" for s in answer.sources)
    return "\n".join(lines)


def main() -> int:
    """Run the chat loop. Returns an exit code (0 = OK, 1 = setup problem)."""
    try:
        settings = get_settings()
    except ConfigError as exc:
        print(f"Configuration error: {exc}")
        return 1

    agent = AgroAgent(settings, load_knowledge_tool())

    print("AgroSage - ask me about farming or the weather. Type 'exit' to quit.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl+Z / Ctrl+C
            break

        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        try:
            print(f"\nAgroSage: {format_answer(agent.ask(question))}")
        except AssistantError as exc:
            # Show the problem but keep the chat running.
            print(f"\nSorry, something went wrong: {exc}")

    print("\nGoodbye!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
