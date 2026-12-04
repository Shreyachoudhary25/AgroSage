"""A simple terminal chat, for trying the assistant before the web UI exists.

Run it with:  python -m agrosage.cli

If a knowledge base has been built (python -m agrosage.ingest), answers use it
and list their sources. Otherwise the chat uses Gemini's general knowledge.
"""

from agrosage.assistant import AgroAssistant, AssistantError
from agrosage.config import INDEX_DIR, ConfigError, get_settings
from agrosage.rag.pipeline import RagAssistant
from agrosage.rag.vector_store import INDEX_FILE, VectorStore, VectorStoreError


def load_rag_assistant(assistant: AgroAssistant) -> RagAssistant | None:
    """Return a RagAssistant if a saved knowledge base exists, else None."""
    if not (INDEX_DIR / INDEX_FILE).is_file():
        return None
    try:
        store = VectorStore.load(INDEX_DIR)
    except VectorStoreError as exc:
        print(f"Knowledge base could not be loaded ({exc}). Continuing without it.")
        return None

    # Imported here because loading the embedding model takes a few seconds,
    # and it is only needed when a knowledge base exists.
    from agrosage.rag.embedder import Embedder

    print(f"Loading knowledge base ({len(store)} chunks) ...")
    return RagAssistant(assistant, store, Embedder())


def answer(question: str, assistant: AgroAssistant, rag: RagAssistant | None) -> str:
    """Get a reply as display text, with a source list when there is one."""
    if rag is None:
        return assistant.ask(question)

    result = rag.ask(question)
    if not result.sources:
        return result.text
    source_lines = "\n".join(f"  - {s.source}, page {s.page}" for s in result.sources)
    return f"{result.text}\n\nSources:\n{source_lines}"


def main() -> int:
    """Run the chat loop. Returns an exit code (0 = OK, 1 = setup problem)."""
    try:
        assistant = AgroAssistant(get_settings())
    except ConfigError as exc:
        print(f"Configuration error: {exc}")
        return 1

    rag = load_rag_assistant(assistant)
    if rag is None:
        print("No knowledge base found - answering from general knowledge.")

    print("AgroSage - ask me about farming. Type 'exit' to quit.")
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
            print(f"\nAgroSage: {answer(question, assistant, rag)}")
        except AssistantError as exc:
            # Show the problem but keep the chat running.
            print(f"\nSorry, something went wrong: {exc}")

    print("\nGoodbye!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
