"""Tests for agrosage.rag.pdf_loader.

tmp_path is a pytest fixture: a fresh temporary folder for each test.
"""

import pytest

from agrosage.rag.pdf_loader import PdfError, load_pdf


def test_reads_text_and_page_numbers(tmp_path, make_pdf):
    path = make_pdf(tmp_path / "guide.pdf", ["Rice needs water.", "Wheat likes loam."])

    pages = load_pdf(path)

    assert [(p.source, p.page) for p in pages] == [("guide.pdf", 1), ("guide.pdf", 2)]
    assert "Rice needs water." in pages[0].text
    assert "Wheat likes loam." in pages[1].text


def test_blank_pages_are_skipped_but_numbering_is_kept(tmp_path, make_pdf):
    path = make_pdf(tmp_path / "guide.pdf", ["", "Only page two has text."])

    pages = load_pdf(path)

    assert len(pages) == 1
    assert pages[0].page == 2


def test_missing_file_raises_pdf_error(tmp_path):
    with pytest.raises(PdfError, match="not found"):
        load_pdf(tmp_path / "nope.pdf")


def test_non_pdf_file_raises_pdf_error(tmp_path):
    path = tmp_path / "fake.pdf"
    path.write_text("this is not a pdf")

    with pytest.raises(PdfError, match="Could not read"):
        load_pdf(path)


def test_pdf_without_text_raises_pdf_error(tmp_path, make_pdf):
    path = make_pdf(tmp_path / "scan.pdf", [""])

    with pytest.raises(PdfError, match="no extractable text"):
        load_pdf(path)
