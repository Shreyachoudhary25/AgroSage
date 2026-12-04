"""Tests for agrosage.rag.pipeline: building the index and retrieving chunks.

No real AI is involved: the embedder is a fake.
"""

import pytest

from agrosage.rag.pipeline import (
    RagError,
    Retriever,
    Source,
    build_index,
    cited_numbers,
    unique_sources,
)
from agrosage.rag.vector_store import VectorStore


@pytest.fixture
def knowledge_base(tmp_path, make_pdf, fake_embedder):
    """A small indexed knowledge base, returned as a loaded VectorStore."""
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    make_pdf(pdf_dir / "rice.pdf", ["Rice grows best in flooded paddy fields."])
    make_pdf(pdf_dir / "soil.pdf", ["Intro.", "Wheat prefers well drained loam soil."])
    build_index(pdf_dir, tmp_path / "index", fake_embedder)
    return VectorStore.load(tmp_path / "index")


def test_build_index_reports_and_saves(tmp_path, make_pdf, fake_embedder):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    make_pdf(pdf_dir / "rice.pdf", ["Rice needs water.", "Harvest when golden."])

    report = build_index(pdf_dir, tmp_path / "index", fake_embedder)

    assert report.files == ["rice.pdf"]
    assert report.pages == 2
    assert report.chunks == 2
    assert report.skipped == {}
    assert len(VectorStore.load(tmp_path / "index")) == 2


def test_build_index_skips_unreadable_pdf(tmp_path, make_pdf, fake_embedder):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    make_pdf(pdf_dir / "good.pdf", ["Rice needs water."])
    (pdf_dir / "broken.pdf").write_text("not a pdf")

    report = build_index(pdf_dir, tmp_path / "index", fake_embedder)

    assert report.files == ["good.pdf"]
    assert "broken.pdf" in report.skipped


def test_build_index_without_pdfs_raises(tmp_path, fake_embedder):
    with pytest.raises(RagError, match="No PDF files"):
        build_index(tmp_path, tmp_path / "index", fake_embedder)


def test_build_index_with_only_unusable_pdfs_raises(tmp_path, fake_embedder):
    (tmp_path / "broken.pdf").write_text("not a pdf")

    with pytest.raises(RagError, match="usable text"):
        build_index(tmp_path, tmp_path / "index", fake_embedder)


def test_retriever_finds_the_relevant_chunk(knowledge_base, fake_embedder):
    retriever = Retriever(knowledge_base, fake_embedder, top_k=1)

    results = retriever.search("What soil does wheat prefer?")

    assert len(results) == 1
    assert results[0].chunk.text == "Wheat prefers well drained loam soil."
    assert (results[0].chunk.source, results[0].chunk.page) == ("soil.pdf", 2)


def test_retriever_drops_chunks_below_the_minimum_score(knowledge_base, fake_embedder):
    retriever = Retriever(knowledge_base, fake_embedder)

    assert retriever.search("tractor engine maintenance") == []


def test_retriever_length_is_the_number_of_chunks(knowledge_base, fake_embedder):
    assert len(Retriever(knowledge_base, fake_embedder)) == 3


def test_unique_sources_lists_each_page_once(tmp_path, make_pdf, fake_embedder):
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    make_pdf(pdf_dir / "rice.pdf", ["rice paddy water " * 150])
    build_index(pdf_dir, tmp_path / "index", fake_embedder)
    store = VectorStore.load(tmp_path / "index")
    assert len(store) > 1

    results = Retriever(store, fake_embedder).search("rice paddy water")

    assert len(results) > 1
    assert unique_sources(results) == [Source(source="rice.pdf", page=1)]


def test_cited_numbers_understands_single_and_grouped_citations():
    assert cited_numbers("Yes [1]. Also [2, 3] and [10].") == {1, 2, 3, 10}
    assert cited_numbers("No citations here.") == set()
