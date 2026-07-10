"""
TraceMind v2 — SourceAdapter interface.

Every source agent (Web, GitHub, Paper, Second-Brain) implements this ABC.
The Planner/Orchestrator only speaks to this interface — adding a new source
means adding a new class, not touching any orchestration code.

Design mirrors ARCHITECTURE.md §3.2 (Nova tools as a Python interface rather
than an MCP server, which is the v1 free-tier substitution).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Domain type returned by every source agent
# ---------------------------------------------------------------------------

@dataclass
class SourceResult:
    """A single candidate source returned by a SourceAdapter.search() call."""

    url: str
    title: str
    snippet: str                          # short extract (2-5 sentences)
    source_type: str                      # "web" | "github" | "paper" | "second_brain"
    metadata: dict[str, Any] = field(default_factory=dict)
    # full_text is populated by crawl_url for top-k sources in the Ranker step
    full_text: Optional[str] = None
    # relevance score assigned by the source (e.g. arXiv relevance, GitHub stars)
    raw_score: float = 0.0


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class SourceAdapter(ABC):
    """
    Abstract source adapter.  All source agents implement this interface.

    Callers (Orchestrator, Planner) only depend on this ABC — adding the
    Second-Brain adapter in v2 extension requires zero changes to existing code.
    """

    @property
    @abstractmethod
    def source_type(self) -> str:
        """Identifier string: "web" | "github" | "paper" | "second_brain"."""

    @abstractmethod
    async def search(
        self,
        query: str,
        *,
        max_results: int = 10,
    ) -> list[SourceResult]:
        """
        Search for `query` and return up to `max_results` SourceResults.

        Must:
          - Apply a timeout on all network calls
          - Retry once on transient failure
          - Return [] (not raise) on persistent failure
        """

    async def crawl_url(self, url: str) -> Optional[str]:
        """
        Fetch and extract the main text content from `url`.
        Default implementation uses httpx + trafilatura.
        Override if the source has a structured API for full text.
        Returns None on failure.
        """
        from app.v2.sources.crawl import fetch_text
        return await fetch_text(url)
