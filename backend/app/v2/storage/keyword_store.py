"""
TraceMind v2 — KeywordStore interface.

Every BM25 / lexical keyword retrieval operation MUST go through this interface
so concrete backends (SQLite FTS5 today, Elasticsearch/Tantivy later) stay
swappable without changing retrieval or agent code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class KeywordDocument:
    """A represented text chunk stored in the keyword / BM25 index."""

    doc_id: str
    text: str
    title: str = ""
    topic: str = ""
    keywords: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class KeywordSearchResult:
    """Returned by BM25 / lexical search."""

    doc_id: str
    text: str
    title: str
    topic: str
    keywords: str
    metadata: dict[str, Any]
    score: float  # Normalized relevance score in (0, 1]


class KeywordStore(ABC):
    """Abstract lexical / BM25 search store."""

    @abstractmethod
    async def initialize(self) -> None:
        """Create FTS tables and indices if they do not exist."""

    @abstractmethod
    async def close(self) -> None:
        """Release underlying connections."""

    @abstractmethod
    async def upsert(self, documents: list[KeywordDocument]) -> None:
        """Insert or update keyword-indexed documents."""

    @abstractmethod
    async def search(
        self,
        query: str,
        *,
        n_results: int = 10,
        filter_metadata: Optional[dict[str, Any]] = None,
    ) -> list[KeywordSearchResult]:
        """Run BM25 search and return up to n_results ranked hits."""

    @abstractmethod
    async def delete(self, doc_ids: list[str]) -> None:
        """Remove documents by doc_id."""

    @abstractmethod
    async def count(self) -> int:
        """Return total number of indexed documents."""
