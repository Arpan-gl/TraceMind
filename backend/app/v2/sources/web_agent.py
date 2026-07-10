"""
TraceMind v2 — Web Agent (SourceAdapter for web search, AGENTS.md §4)

Implements the SourceAdapter interface for web search + crawl.

Search strategy (free-tier, per ARCHITECTURE.md §3.2):
  Primary:  DuckDuckGo (duckduckgo-search library, no API key needed)
  Fallback: Tavily (if TAVILY_API_KEY is set in environment)

No LLM is used in this module — query generation happens at the caller
level (Orchestrator) if needed.  The adapter just fetches.

Timeout + one retry on all network calls.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from app.v2.config_loader import V2Config, get_v2_config
from app.v2.sources.source_adapter import SourceAdapter, SourceResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DuckDuckGo search
# ---------------------------------------------------------------------------

async def _ddg_search(query: str, max_results: int, timeout: float) -> list[SourceResult]:
    """Search DuckDuckGo and return SourceResults. Returns [] on failure."""
    def _sync_search():
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            return list(ddgs.text(query, max_results=max_results))

    for attempt in range(2):
        try:
            raw = await asyncio.wait_for(
                asyncio.to_thread(_sync_search),
                timeout=timeout,
            )
            results = []
            for item in raw:
                results.append(SourceResult(
                    url=item.get("href", ""),
                    title=item.get("title", ""),
                    snippet=item.get("body", ""),
                    source_type="web",
                    metadata={"provider": "duckduckgo"},
                    raw_score=0.0,
                ))
            return results
        except asyncio.TimeoutError:
            if attempt == 0:
                logger.warning("DuckDuckGo timeout for %r, retrying...", query)
                await asyncio.sleep(1.5)
            else:
                logger.error("DuckDuckGo timeout after retry for %r", query)
        except Exception as exc:
            logger.error("DuckDuckGo search failed for %r: %s", query, exc)
            break
    return []


# ---------------------------------------------------------------------------
# Tavily search (optional, requires API key)
# ---------------------------------------------------------------------------

async def _tavily_search(
    query: str,
    max_results: int,
    timeout: float,
    api_key: str,
) -> list[SourceResult]:
    """Search Tavily and return SourceResults. Returns [] on failure."""
    import httpx

    url = "https://api.tavily.com/search"
    payload = {
        "api_key": api_key,
        "query": query,
        "max_results": max_results,
        "search_depth": "basic",
        "include_answer": False,
    }

    for attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()

            results = []
            for item in data.get("results", []):
                results.append(SourceResult(
                    url=item.get("url", ""),
                    title=item.get("title", ""),
                    snippet=item.get("content", ""),
                    source_type="web",
                    metadata={"provider": "tavily", "score": item.get("score", 0.0)},
                    raw_score=float(item.get("score", 0.0)),
                ))
            return results

        except httpx.TimeoutException:
            if attempt == 0:
                logger.warning("Tavily timeout for %r, retrying...", query)
                await asyncio.sleep(1.5)
            else:
                logger.error("Tavily timeout after retry for %r", query)
        except Exception as exc:
            logger.error("Tavily search failed for %r: %s", query, exc)
            break
    return []


# ---------------------------------------------------------------------------
# WebAgent
# ---------------------------------------------------------------------------

class WebAgent(SourceAdapter):
    """
    Web search SourceAdapter.

    Search order:
      1. DuckDuckGo (always tried, no key needed)
      2. If results empty AND Tavily key configured → try Tavily
    """

    def __init__(self, cfg: Optional[V2Config] = None) -> None:
        self._cfg = cfg

    @property
    def source_type(self) -> str:
        return "web"

    async def search(self, query: str, *, max_results: int = 10) -> list[SourceResult]:
        cfg = self._cfg or get_v2_config()
        timeout = float(cfg.search.timeout_seconds)

        # Primary: DuckDuckGo
        try:
            results = await _ddg_search(query, max_results, timeout)
        except Exception as exc:
            logger.error("WebAgent DDG search raised unexpectedly: %s", exc)
            results = []

        # Fallback to Tavily if DDG returned nothing and key is configured
        if not results and cfg.tavily_api_key:
            logger.info("DDG returned 0 results, falling back to Tavily for %r", query)
            try:
                results = await _tavily_search(query, max_results, timeout, cfg.tavily_api_key)
            except Exception as exc:
                logger.error("WebAgent Tavily fallback raised unexpectedly: %s", exc)
                results = []

        if not results:
            logger.warning("Web search returned 0 results for %r", query)

        return results[:max_results]
