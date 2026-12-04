"""Tests for agrosage.rag.vector_store (uses the fake embedder from conftest)."""

import numpy as np
import pytest

from agrosage.rag.chunker import Chunk
from agrosage.rag.vector_store import VectorStore, VectorStoreError

CHUNKS = [
    Chunk(text="Rice grows best in flooded paddy fields.", source="a.pdf", page=1),
    Chunk(text="Wheat prefers well drained loam soil.", source="a.pdf", page=2),
    Chunk(text="Drip irrigation saves water in orchards.", source="b.pdf", page=1),
]


def make_store(embedder):
    store = VectorStore(dimension=embedder.dimension)
    store.add(CHUNKS, embedder.embed([chunk.text for chunk in CHUNKS]))
    return store


def test_search_returns_most_similar_chunk_first(fake_embedder):
    store = make_store(fake_embedder)

    results = store.search(fake_embedder.embed(["drip irrigation water"])[0], k=2)

    assert len(results) == 2
    assert results[0].chunk == CHUNKS[2]
    assert results[0].score >= results[1].score


def test_k_larger_than_store_returns_everything(fake_embedder):
    store = make_store(fake_embedder)

    assert len(store.search(fake_embedder.embed(["rice"])[0], k=10)) == 3


def test_search_on_empty_store_returns_nothing():
    store = VectorStore(dimension=8)

    assert store.search(np.ones(8, dtype=np.float32)) == []


def test_save_and_load_round_trip(tmp_path, fake_embedder):
    make_store(fake_embedder).save(tmp_path / "index")

    loaded = VectorStore.load(tmp_path / "index")

    assert len(loaded) == 3
    results = loaded.search(fake_embedder.embed(["wheat loam soil"])[0], k=1)
    assert results[0].chunk == CHUNKS[1]


def test_load_from_empty_folder_raises(tmp_path):
    with pytest.raises(VectorStoreError, match="No saved index"):
        VectorStore.load(tmp_path)


def test_add_rejects_wrong_vector_size():
    store = VectorStore(dimension=8)

    with pytest.raises(VectorStoreError, match="shape"):
        store.add(CHUNKS[:1], np.ones((1, 5), dtype=np.float32))


def test_add_rejects_mismatched_counts():
    store = VectorStore(dimension=8)

    with pytest.raises(VectorStoreError, match="must match"):
        store.add(CHUNKS[:2], np.ones((1, 8), dtype=np.float32))


def test_search_rejects_wrong_query_size(fake_embedder):
    store = make_store(fake_embedder)

    with pytest.raises(VectorStoreError, match="dimensions"):
        store.search(np.ones(5, dtype=np.float32))
