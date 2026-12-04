"""Build the knowledge base from your PDFs.

Put PDF files in data/pdfs/ and run:  python -m agrosage.ingest
Run it again whenever you add, remove, or change PDFs (it rebuilds everything).
"""

from agrosage.config import INDEX_DIR, PDF_DIR
from agrosage.rag.embedder import Embedder
from agrosage.rag.pipeline import RagError, build_index


def main() -> int:
    """Build the index. Returns an exit code (0 = OK, 1 = nothing indexed)."""
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Reading PDFs from {PDF_DIR} ...")
    # Check before loading the embedding model, which takes several seconds.
    if not any(PDF_DIR.glob("*.pdf")):
        print(f"Nothing indexed: no PDF files in {PDF_DIR}. Add some and run again.")
        return 1

    print("Loading the embedding model (the first run downloads about 90 MB) ...")
    try:
        report = build_index(PDF_DIR, INDEX_DIR, Embedder())
    except RagError as exc:
        print(f"Nothing indexed: {exc}")
        return 1

    print(
        f"Indexed {len(report.files)} file(s), {report.pages} page(s), "
        f"{report.chunks} chunk(s). Saved to {INDEX_DIR}."
    )
    for name, reason in report.skipped.items():
        print(f"Skipped {name}: {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
