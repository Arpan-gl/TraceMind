"""
TraceMind v2 — Chroma implementation of VectorStore.

Uses Chroma's local embedded mode (no server needed).  The embedding function
is Chroma's default (`all-MiniLM-L6-v2` via sentence-transformers, free,
runs locally).

The upgrade seam: to swap Chroma for Qdrant, create QdrantVectorStore
implementing the same VectorStore ABC and change one line in app startup.
No agent code changes required.

ASSUMPTION: We use Chroma's default embedding function (all-MiniLM-L6-v2)
because it is free and runs offline.  If a different embedding model is
needed later, add `embedding_function` to config.yaml under `storage:` and
update this class — agents don't need to change.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.v2.storage.vector_store import (
    VectorDocument,
    VectorSearchResult,
    VectorStore,
)


class ChromaVectorStore(VectorStore):
    """
    Chroma-backed VectorStore.  All Chroma calls are synchronous (Chroma has
    no async client), so we run them in a thread pool via asyncio.to_thread to
    keep the FastAPI event loop non-blocking.

    Usage:
        store = ChromaVectorStore(path="data/chroma", collection="tracemind_wiki")
        await store.initialize()
        await store.upsert([VectorDocument(doc_id="1", text="hello world")])
        results = await store.search("hello")
        await store.close()
    """

    def __init__(
        self,
        path: str,
        collection: str,
        host: str = "",
        port: int = 8000,
    ) -> None:
        self._path = path
        self._collection_name = collection
        self._host = host
        self._port = port
        self._client: Optional[chromadb.Client] = None
        self._collection = None
        self._embed_lock = threading.Lock()
        self._embed_warmed = False

    def _ensure_embedder_warm(self) -> None:
        if self._embed_warmed or self._collection is None:
            return
        with self._embed_lock:
            if self._embed_warmed:
                return
            try:
                ef = getattr(self._collection, "_embedding_function", None)
                if ef is not None:
                    ef(["warmup"])
            except Exception:
                pass
            self._embed_warmed = True

    # ------ Lifecycle -------------------------------------------------------

    async def initialize(self) -> None:
        """Create (or open) the Chroma collection (persistent local or remote server)."""
        def _init_sync():
            if self._host:
                client = chromadb.HttpClient(
                    host=self._host,
                    port=self._port,
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
            else:
                Path(self._path).mkdir(parents=True, exist_ok=True)
                client = chromadb.PersistentClient(
                    path=self._path,
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
            # get_or_create is idempotent
            collection = client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            return client, collection

        self._client, self._collection = await asyncio.to_thread(_init_sync)

    async def close(self) -> None:
        # Chroma's embedded client has no explicit close; just drop the ref.
        self._client = None
        self._collection = None

    # ------ Private helpers -------------------------------------------------

    def _assert_ready(self):
        if self._collection is None:
            raise RuntimeError(
                "ChromaVectorStore not initialized. Call await store.initialize() first."
            )

    # ------ Core operations -------------------------------------------------

    # Sentinel key injected when a document has no metadata.
    # Chroma >= 0.6 rejects empty metadata dicts, so we must pass something.
    # The sentinel is stripped from search results so callers never see it.
    _EMPTY_META_SENTINEL = "_tm"

    @staticmethod
    def _sanitize_metadatas(metadatas: list[dict]) -> list[dict]:
        """Replace empty dicts with a sentinel so Chroma doesn't reject them."""
        return [
            m if m else {"_tm": "1"}
            for m in metadatas
        ]

    @staticmethod
    def _strip_sentinel(meta: dict) -> dict:
        """Remove the internal sentinel key from a returned metadata dict."""
        return {k: v for k, v in meta.items() if k != "_tm"}

    async def upsert(self, documents: list[VectorDocument]) -> None:
        self._assert_ready()
        if not documents:
            return

        def _upsert_sync():
            self._ensure_embedder_warm()
            ids = [d.doc_id for d in documents]
            texts = [d.text for d in documents]
            # Chroma >= 0.6 requires non-empty metadata dicts — sanitize.
            metadatas = self._sanitize_metadatas([d.metadata for d in documents])
            embeddings = [d.embedding for d in documents]

            if any(e is not None for e in embeddings):
                # ASSUMPTION: either all docs have embeddings or none do in a batch.
                if all(e is not None for e in embeddings):
                    self._collection.upsert(
                        ids=ids,
                        embeddings=embeddings,
                        documents=texts,
                        metadatas=metadatas,
                    )
                    return
            # Let Chroma's default embedding function handle it
            self._collection.upsert(
                ids=ids,
                documents=texts,
                metadatas=metadatas,
            )

        await asyncio.to_thread(_upsert_sync)

    async def search(
        self,
        query: str,
        *,
        n_results: int = 10,
        filter_metadata: Optional[dict[str, Any]] = None,
    ) -> list[VectorSearchResult]:
        self._assert_ready()

        def _search_sync():
            self._ensure_embedder_warm()
            kwargs: dict[str, Any] = {
                "query_texts": [query],
                "n_results": n_results,
                "include": ["documents", "metadatas", "distances"],
            }
            if filter_metadata:
                # Chroma's where clause expects {"key": {"$eq": value}}
                # ASSUMPTION: simple equality filters only for v1.
                kwargs["where"] = {
                    k: {"$eq": v} for k, v in filter_metadata.items()
                }
            return self._collection.query(**kwargs)

        raw = await asyncio.to_thread(_search_sync)

        results = []
        ids_list = raw.get("ids", [[]])[0]
        docs_list = raw.get("documents", [[]])[0]
        metas_list = raw.get("metadatas", [[]])[0]
        # Chroma returns distances (lower is more similar for cosine).
        # Convert to similarity: score = 1 - distance (for cosine space).
        dists_list = raw.get("distances", [[]])[0]

        for doc_id, text, meta, dist in zip(
            ids_list, docs_list, metas_list, dists_list
        ):
            # Strip the internal sentinel key before returning to callers.
            clean_meta = self._strip_sentinel(meta) if meta else {}
            results.append(
                VectorSearchResult(
                    doc_id=doc_id,
                    text=text or "",
                    metadata=clean_meta,
                    score=float(1.0 - dist),
                )
            )
        return results

    async def delete(self, doc_ids: list[str]) -> None:
        self._assert_ready()
        if not doc_ids:
            return

        def _delete_sync():
            self._collection.delete(ids=doc_ids)

        await asyncio.to_thread(_delete_sync)

    async def count(self) -> int:
        self._assert_ready()
        return await asyncio.to_thread(self._collection.count)
