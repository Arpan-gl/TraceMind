"""
Unit + integration tests for app.v2.storage.vector_store +
app.v2.storage.chroma_vector_store (Build Order Step 3).

Uses a temporary Chroma directory — no external services required.
Chroma downloads all-MiniLM-L6-v2 on first run (~85MB, cached after that).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio

from app.v2.storage.vector_store import VectorDocument, VectorStore
from app.v2.storage.chroma_vector_store import ChromaVectorStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest_asyncio.fixture()
async def store(tmp_path: Path):
    s = ChromaVectorStore(
        path=str(tmp_path / "chroma"),
        collection="test_collection",
    )
    await s.initialize()
    yield s
    await s.close()


def make_doc(doc_id: str, text: str, **meta) -> VectorDocument:
    return VectorDocument(doc_id=doc_id, text=text, metadata=meta)


# ---------------------------------------------------------------------------
# Tests: Interface compliance
# ---------------------------------------------------------------------------

def test_chroma_vector_store_is_vector_store(tmp_path: Path):
    s = ChromaVectorStore(str(tmp_path), "col")
    assert isinstance(s, VectorStore)


# ---------------------------------------------------------------------------
# Tests: initialize
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_initialize_creates_collection(tmp_path: Path):
    s = ChromaVectorStore(str(tmp_path / "chroma"), "wiki")
    await s.initialize()
    count = await s.count()
    assert count == 0
    await s.close()


@pytest.mark.asyncio
async def test_initialize_is_idempotent(tmp_path: Path):
    """Calling initialize twice should not raise or reset the collection."""
    s = ChromaVectorStore(str(tmp_path / "chroma"), "wiki")
    await s.initialize()
    await s.upsert([make_doc("d1", "hello world")])
    await s.close()

    # Re-open — data should still be there
    s2 = ChromaVectorStore(str(tmp_path / "chroma"), "wiki")
    await s2.initialize()
    assert await s2.count() == 1
    await s2.close()


# ---------------------------------------------------------------------------
# Tests: upsert + count
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_upsert_single_doc(store: ChromaVectorStore):
    await store.upsert([make_doc("doc1", "Rust ownership model")])
    assert await store.count() == 1


@pytest.mark.asyncio
async def test_upsert_multiple_docs(store: ChromaVectorStore):
    docs = [
        make_doc("d1", "Rust borrow checker rules"),
        make_doc("d2", "Python garbage collection"),
        make_doc("d3", "Go goroutines and channels"),
    ]
    await store.upsert(docs)
    assert await store.count() == 3


@pytest.mark.asyncio
async def test_upsert_is_idempotent(store: ChromaVectorStore):
    doc = make_doc("d1", "original text", tag="v1")
    await store.upsert([doc])
    # Upsert same id with different text
    doc2 = make_doc("d1", "updated text", tag="v2")
    await store.upsert([doc2])
    assert await store.count() == 1  # still 1, not 2


@pytest.mark.asyncio
async def test_upsert_empty_list_is_noop(store: ChromaVectorStore):
    await store.upsert([])
    assert await store.count() == 0


# ---------------------------------------------------------------------------
# Tests: search
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_search_returns_relevant_results(store: ChromaVectorStore):
    await store.upsert([
        make_doc("r1", "Rust ownership and borrow checker"),
        make_doc("r2", "Python memory management and garbage collection"),
        make_doc("r3", "JavaScript event loop and promises"),
    ])

    results = await store.search("Rust memory safety", n_results=2)
    assert len(results) > 0
    # The Rust doc should be in the top results
    ids = [r.doc_id for r in results]
    assert "r1" in ids


@pytest.mark.asyncio
async def test_search_score_is_between_0_and_1(store: ChromaVectorStore):
    await store.upsert([make_doc("d1", "machine learning transformers")])
    results = await store.search("deep learning neural networks", n_results=1)
    assert len(results) == 1
    assert 0.0 <= results[0].score <= 1.0


@pytest.mark.asyncio
async def test_search_returns_text_and_metadata(store: ChromaVectorStore):
    await store.upsert([make_doc("d1", "hello world", source="web", topic="test")])
    results = await store.search("hello", n_results=1)
    assert results[0].text == "hello world"
    assert results[0].metadata.get("source") == "web"


@pytest.mark.asyncio
async def test_search_n_results_respected(store: ChromaVectorStore):
    for i in range(5):
        await store.upsert([make_doc(f"d{i}", f"document about topic {i}")])
    results = await store.search("topic", n_results=2)
    assert len(results) <= 2


# ---------------------------------------------------------------------------
# Tests: delete
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_delete_removes_docs(store: ChromaVectorStore):
    await store.upsert([make_doc("d1", "text"), make_doc("d2", "text2")])
    await store.delete(["d1"])
    assert await store.count() == 1


@pytest.mark.asyncio
async def test_delete_empty_list_is_noop(store: ChromaVectorStore):
    await store.upsert([make_doc("d1", "text")])
    await store.delete([])
    assert await store.count() == 1


@pytest.mark.asyncio
async def test_delete_missing_ids_does_not_raise(store: ChromaVectorStore):
    # Should not raise even if ids don't exist
    await store.delete(["nonexistent-id"])


# ---------------------------------------------------------------------------
# Tests: not-initialized guard
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_upsert_raises_if_not_initialized(tmp_path: Path):
    s = ChromaVectorStore(str(tmp_path / "chroma"), "col")
    with pytest.raises(RuntimeError, match="not initialized"):
        await s.upsert([make_doc("d1", "text")])


# ---------------------------------------------------------------------------
# Regression: sentinel key must NOT leak back to callers (Chroma >= 0.6 fix)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_empty_metadata_sentinel_not_in_search_results(store: ChromaVectorStore):
    """
    When a doc is stored with empty metadata, the internal sentinel key
    '_tm' must NOT appear in the metadata returned by search().
    """
    await store.upsert([make_doc("d1", "sentinel regression test")])
    results = await store.search("sentinel regression", n_results=1)
    assert len(results) == 1
    assert "_tm" not in results[0].metadata


@pytest.mark.asyncio
async def test_empty_metadata_docs_are_stored_and_retrievable(store: ChromaVectorStore):
    """Docs with no metadata at all must still upsert and be found by search."""
    await store.upsert([make_doc("d1", "Rust ownership model")])
    assert await store.count() == 1
    results = await store.search("Rust", n_results=1)
    assert len(results) == 1
    assert results[0].doc_id == "d1"
    # Metadata should be empty dict (sentinel stripped)
    assert results[0].metadata == {}


@pytest.mark.asyncio
async def test_initialize_uses_http_client_when_host_set(tmp_path: Path):
    from unittest.mock import MagicMock, patch
    s = ChromaVectorStore(str(tmp_path / "chroma"), "wiki", host="localhost", port=8000)
    
    mock_client = MagicMock()
    mock_collection = MagicMock()
    mock_client.get_or_create_collection.return_value = mock_collection
    
    with patch("chromadb.HttpClient", return_value=mock_client) as mock_http:
        await s.initialize()
        
    mock_http.assert_called_once()
    assert s._client == mock_client
    assert s._collection == mock_collection
    await s.close()

