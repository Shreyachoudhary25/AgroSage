"""Step 1 of RAG: extract text from PDF files, page by page."""

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError


class PdfError(Exception):
    """Raised when a PDF cannot be read or contains no usable text."""


@dataclass(frozen=True)
class PageText:
    """The text of one PDF page, plus where it came from."""

    source: str  # file name, e.g. "rice_guide.pdf"
    page: int  # page number, starting at 1 (as a human would count)
    text: str


def load_pdf(path: Path) -> list[PageText]:
    """Return the text of every non-empty page in a PDF.

    Raises:
        PdfError: if the file is missing, is not a valid PDF, or has no
            extractable text (for example a scanned PDF made only of images).
    """
    path = Path(path)
    if not path.is_file():
        raise PdfError(f"PDF not found: {path}")

    try:
        reader = PdfReader(path)
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(PageText(source=path.name, page=number, text=text))
    except (PyPdfError, OSError, ValueError) as exc:
        raise PdfError(f"Could not read {path.name}: {exc}") from exc

    if not pages:
        raise PdfError(
            f"{path.name} has no extractable text (it may be a scanned document)."
        )
    return pages
