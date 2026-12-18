"""
TraceMind v2 — Paper Agent (SourceAdapter, AGENTS.md §4)

Implements SourceAdapter for academic paper search via the arXiv API.
arXiv's Atom feed API is free, unauthenticated, and has no official rate limit
stated (ASSUMPTION: 1 req/sec is safe per their robots.txt).

Input:  one sub-question
Output: list[SourceResult] — papers with title, abstract, authors, pdf URL.
        abstract is used as snippet; pdf URL stored in metadata (full_text
        fetch is skipped for papers since abstracts are usually sufficient
        for ranking — full PDF download is reserved for top-k in the Ranker).
"""

from __future__ import annotations

import asyncio
import logging
import xml.etree.ElementTree as ET
from typing import Optional
from urllib.parse import quote_plus, urlencode

import httpx

from app.v2.config_loader import V2Config, get_v2_config
from app.v2.sources.source_adapter import SourceAdapter, SourceResult

logger = logging.getLogger(__name__)

_ARXIV_BASE = "http://export.arxiv.org/api/query"
_ATOM_NS = "http://www.w3.org/2005/Atom"
_ARXIV_NS = "http://arxiv.org/schemas/atom"
_UA = "TraceMind-Research-Bot/1.0"


def _parse_arxiv_feed(xml_text: str) -> list[dict]:
    """Parse arXiv Atom feed into list of dicts."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        logger.error("arXiv XML parse error: %s", exc)
        return []

    papers = []
    for entry in root.findall(f"{{{_ATOM_NS}}}entry"):
        def text(tag: str, ns: str = _ATOM_NS) -> str:
            el = entry.find(f"{{{ns}}}{tag}")
            return el.text.strip() if el is not None and el.text else ""

        # arXiv id looks like "http://arxiv.org/abs/2301.12345v1"
        arxiv_id = text("id")
        abstract_url = arxiv_id  # the abs page IS the canonical URL
        pdf_url = arxiv_id.replace("/abs/", "/pdf/") if "/abs/" in arxiv_id else ""

        authors = [
            author.find(f"{{{_ATOM_NS}}}name").text.strip()
            for author in entry.findall(f"{{{_ATOM_NS}}}author")
            if author.find(f"{{{_ATOM_NS}}}name") is not None
        ]

        published = text("published")
        categories = [
            cat.attrib.get("term", "")
            for cat in entry.findall(f"{{{_ATOM_NS}}}category")
        ]

        papers.append({
            "id": arxiv_id,
            "title": text("title").replace("\n", " "),
            "abstract": text("summary").replace("\n", " "),
            "authors": authors,
            "published": published[:10],  # YYYY-MM-DD
            "url": abstract_url,
            "pdf_url": pdf_url,
            "categories": categories,
        })

    return papers


class PaperAgent(SourceAdapter):
    """
    arXiv paper search SourceAdapter.
    Queries the arXiv Atom API and returns papers as SourceResults.
    Abstract is used as snippet; full PDF fetch is skipped in v1
    (reserved for Ranker top-k step).
    """

    def __init__(self, cfg: Optional[V2Config] = None) -> None:
        self._cfg = cfg

    @property
    def source_type(self) -> str:
        return "paper"

    async def search(self, query: str, *, max_results: int = 10) -> list[SourceResult]:
        cfg = self._cfg or get_v2_config()
        timeout = float(cfg.search.timeout_seconds)

        params = urlencode({
            "search_query": f"all:{quote_plus(query)}",
            "start": 0,
            "max_results": min(max_results, 20),  # arXiv cap
            "sortBy": "relevance",
            "sortOrder": "descending",
        })
        url = f"{_ARXIV_BASE}?{params}"

        for attempt in range(2):
            try:
                async with httpx.AsyncClient(
                    timeout=timeout,
                    headers={"User-Agent": _UA},
                ) as client:
                    resp = await client.get(url)
                    resp.raise_for_status()
                    xml_text = resp.text

                papers = await asyncio.to_thread(_parse_arxiv_feed, xml_text)

                results = []
                for i, p in enumerate(papers[:max_results]):
                    results.append(SourceResult(
                        url=p["url"],
                        title=p["title"],
                        snippet=p["abstract"][:600],  # truncate for token budget
                        source_type="paper",
                        metadata={
                            "authors": p["authors"],
                            "published": p["published"],
                            "pdf_url": p["pdf_url"],
                            "categories": p["categories"],
                            "arxiv_id": p["id"],
                        },
                        raw_score=float(max_results - i),  # relevance rank score
                    ))
                return results

            except httpx.TimeoutException:
                if attempt == 0:
                    logger.warning("arXiv timeout for %r, retrying...", query)
                    await asyncio.sleep(2.0)
                else:
                    logger.error("arXiv timeout after retry for %r", query)
            except Exception as exc:
                logger.error("arXiv search failed for %r: %s", query, exc)
                break

        return []
