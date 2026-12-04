"""Tests for agrosage.rag.pipeline: building the index and answering with sources.

No real AI is involved: the embedder and the Gemini assistant are both fakes.
"""

import pytest

from agrosage.rag.pipeline import (
    RagAssistant,
    RagError,
    Source,
    build_index,
    cited_numbers,
)
from agrosage.rag.vector_store import VectorStore


class FakeAssistant:
    """Stands in for AgroAssistant; records the prompts it receives."""

    def __init__(self):
        self.prompts = []

    def ask(self, prompt):
        self.prompts.append(prompt)
        return "fake answer"


@pytest.fixture
def knowledge_base(tmp_path, make_pdf, fake_embedder):
    """A small indexed knowledge base, returned as a loaded VectorStore."""
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    make_pdf(pdf_dir / "rice.pdf", ["Rice grows best in flooded paddy fields."])
    make_pdf(pdf_dir / "soil.pdf", ["Intro.", "Wheat prefers well drained loam soil."])
    build_index(pdf_dir, tmp_path / "index", fake_embedder)
    return VectorStore.load(tmp_path / "index")


# --- build_index -----------------------------------------------------------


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


# --- RagAssistant ----------------------------------------------------------


def test_relevant_question_gets_excerpts_and_sources(knowledge_base, fake_embedder):
    assistant = FakeAssistant()
    rag = RagAssistant(assistant, knowledge_base, fake_embedder, top_k=1)

    answer = rag.ask("What soil does wheat prefer?")

    assert answer.text == "fake answer"
    assert answer.sources == [Source(source="soil.pdf", page=2)]
    prompt = assistant.prompts[0]
    assert "Wheat prefers well drained loam soil." in prompt
    assert "soil.pdf, page 2" in prompt
    assert "What soil does wheat prefer?" in prompt


def test_unrelated_question_is_sent_plain_with_no_sources(knowledge_base, fake_embedder):
    assistant = FakeAssistant()
    rag = RagAssistant(assistant, knowledge_base, fake_embedder)

    answer = rag.ask("tractor engine maintenance")

    assert answer.sources == []
    assert assistant.prompts == ["tractor engine maintenance"]


def test_sources_are_not_repeated(tmp_path, make_pdf, fake_embedder):
    # One long page becomes several chunks that all cite the same page.
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    make_pdf(pdf_dir / "rice.pdf", ["rice paddy water " * 150])
    build_index(pdf_dir, tmp_path / "index", fake_embedder)
    store = VectorStore.load(tmp_path / "index")
    assert len(store) > 1

    answer = RagAssistant(FakeAssistant(), store, fake_embedder).ask("rice paddy water")

    assert answer.sources == [Source(source="rice.pdf", page=1)]


def test_only_cited_excerpts_are_listed_as_sources(knowledge_base, fake_embedder):
    assistant = FakeAssistant()
    assistant.ask = lambda prompt: "Wheat prefers loam soil [1]."
    # min_score=0 so every chunk is retrieved; only excerpt [1] is cited.
    rag = RagAssistant(assistant, knowledge_base, fake_embedder, min_score=0.0)

    answer = rag.ask("What soil does wheat prefer?")

    assert answer.sources == [Source(source="soil.pdf", page=2)]


def test_cited_numbers_understands_single_and_grouped_citations():
    assert cited_numbers("Yes [1]. Also [2, 3] and [10].") == {1, 2, 3, 10}
    assert cited_numbers("No citations here.") == set()


def test_empty_question_is_rejected(knowledge_base, fake_embedder):
    assistant = FakeAssistant()
    rag = RagAssistant(assistant, knowledge_base, fake_embedder)

    with pytest.raises(ValueError):
        rag.ask("  ")
    assert assistant.prompts == []
