"""Tests for agrosage.rag.chunker."""

import pytest

from agrosage.rag.chunker import Chunk, chunk_pages, split_text
from agrosage.rag.pdf_loader import PageText


def test_short_text_is_one_chunk():
    assert split_text("Rice needs water.", chunk_size=100, overlap=10) == [
        "Rice needs water."
    ]


def test_empty_text_gives_no_chunks():
    assert split_text("   \n  ", chunk_size=100, overlap=10) == []


def test_line_breaks_and_extra_spaces_are_collapsed():
    assert split_text("Rice\nneeds   water.", chunk_size=100, overlap=0) == [
        "Rice needs water."
    ]


def test_long_text_is_split_within_size_limit():
    text = " ".join(f"word{i}" for i in range(200))

    pieces = split_text(text, chunk_size=100, overlap=20)

    assert len(pieces) > 1
    assert all(len(piece) <= 100 for piece in pieces)
    # Nothing is lost: every word appears in at least one chunk.
    assert all(any(word in piece.split() for piece in pieces) for word in text.split())


def test_neighbouring_chunks_overlap():
    text = " ".join(f"word{i}" for i in range(200))

    pieces = split_text(text, chunk_size=100, overlap=20)

    # The start of chunk 2 repeats text from the end of chunk 1.
    assert pieces[1].split()[0] in pieces[0].split()


def test_text_without_spaces_is_still_split():
    pieces = split_text("x" * 250, chunk_size=100, overlap=10)

    assert all(len(piece) <= 100 for piece in pieces)
    assert len(pieces) == 3


@pytest.mark.parametrize(
    "chunk_size, overlap", [(0, 0), (-5, 0), (100, -1), (100, 51)]
)
def test_invalid_sizes_are_rejected(chunk_size, overlap):
    with pytest.raises(ValueError):
        split_text("some text", chunk_size=chunk_size, overlap=overlap)


def test_chunk_pages_keeps_source_and_page():
    pages = [
        PageText(source="guide.pdf", page=1, text="Soil health matters."),
        PageText(source="guide.pdf", page=2, text="Irrigate in the morning."),
    ]

    assert chunk_pages(pages) == [
        Chunk(text="Soil health matters.", source="guide.pdf", page=1),
        Chunk(text="Irrigate in the morning.", source="guide.pdf", page=2),
    ]
