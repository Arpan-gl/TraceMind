"""
TraceMind v2 — VectorStore interface.

Every vector/embedding operation MUST go through this interface.
Never call Chroma directly from agent code — the upgrade seam (§5 of
ARCHITECTURE.md) requires that swapping Chroma for Qdrant/Weaviate touches
only the implementation class, not the callers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Domain types
# ---------------------------------------------------------------------------

@dataclass
class VectorDocument:
    """A document (chunk) to be stored with its embedding."""

    doc_id: str                           # stable unique identifier
    text: str                             # the text content to embed
    metadata: dict[str, Any] = field(default_factory=dict)
    # embedding is optional on input — the store generates it if absent
    embedding: Optional[list[float]] = None


@dataclass
class VectorSearchResult:
    """Returned by similarity search."""

    doc_id: str
    text: str
    metadata: dict[str, Any]
    score: float                          # cosine similarity (0..1, higher is better)


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class VectorStore(ABC):
    """
    Abstract vector store.  All embedding/search operations in TraceMind v2
    use this interface.  Concrete implementations: ChromaVectorStore (v1),
    QdrantVectorStore (Phase 3 upgrade in ROADMAP.md).
    """

    @abstractmethod
    async def upsert(self, documents: list[VectorDocument]) -> None:
        """
        Embed and store documents.  If a doc_id already exists, the stored
        embedding and metadata are replaced.
        """

    @abstractmethod
    async def search(
        self,
        query: str,
        *,
        n_results: int = 10,
        filter_metadata: Optional[dict[str, Any]] = None,
    ) -> list[VectorSearchResult]:
        """
        Embed `query` and return the top-n most similar documents.
        Optional `filter_metadata` narrows the search to docs matching
        all the given key=value pairs.
        """

    @abstractmethod
    async def delete(self, doc_ids: list[str]) -> None:
        """Delete documents by id.  Silently ignores missing ids."""

    @abstractmethod
    async def count(self) -> int:
        """Return the number of documents in the store."""

    @abstractmethod
    async def initialize(self) -> None:
        """
        Create collection / index if it doesn't exist.
        Call once on app startup.
        """

    @abstractmethod
    async def close(self) -> None:
        """Release any held resources."""
