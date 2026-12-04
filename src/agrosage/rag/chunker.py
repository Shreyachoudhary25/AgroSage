"""Step 2 of RAG: cut page text into small overlapping chunks.

Why chunk? A whole PDF is too long and too mixed to search well. Small chunks
let us find the few paragraphs that actually answer a question.

Why overlap? If a sentence is cut at a chunk boundary, the overlap repeats the
end of one chunk at the start of the next, so no idea is lost at the seam.
"""

from dataclasses import dataclass

from agrosage.rag.pdf_loader import PageText

DEFAULT_CHUNK_SIZE = 1000  # characters (roughly 150-200 words)
DEFAULT_OVERLAP = 200  # characters shared between neighbouring chunks


@dataclass(frozen=True)
class Chunk:
    """A piece of text small enough to embed, with its origin for citations."""

    text: str
    source: str  # PDF file name
    page: int  # page number, starting at 1


def split_text(
    text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP
) -> list[str]:
    """Split text into pieces of at most chunk_size characters.

    Pieces end at a space where possible, so words are not cut in half.

    Raises:
        ValueError: if chunk_size is not positive, or overlap is negative or
            larger than half of chunk_size (which would stall the splitting).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap > chunk_size // 2:
        raise ValueError("overlap must be between 0 and half of chunk_size.")

    # Collapse line breaks and repeated spaces that PDFs often contain.
    text = " ".join(text.split())

    pieces = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Prefer to stop at the last space in the second half of the window.
            space = text.rfind(" ", start + chunk_size // 2, end)
            if space != -1:
                end = space
        pieces.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap  # step back so neighbouring chunks overlap
    return [piece for piece in pieces if piece]


def chunk_pages(
    pages: list[PageText],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Chunk every page, keeping each chunk's file name and page number.

    Chunks never span two pages. That keeps page citations exact and the code
    simple, at the small cost of a possible break where a page ends.
    """
    chunks = []
    for page in pages:
        for piece in split_text(page.text, chunk_size, overlap):
            chunks.append(Chunk(text=piece, source=page.source, page=page.page))
    return chunks
