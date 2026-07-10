"""
TraceMind v2 — URL crawl utility (ARCHITECTURE.md §3.2 crawl_url tool).

Used by all SourceAdapters to turn a URL into clean extracted text.
httpx fetches, trafilatura extracts the main article body.
Timeout + one retry enforced here so individual adapters don't duplicate logic.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

# ASSUMPTION: accept common text content types; skip binary/media URLs
_ACCEPT = "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8"
_UA = "TraceMind-Research-Bot/1.0 (research crawler; contact via GitHub)"


async def fetch_text(
    url: str,
    *,
    timeout: float = 20.0,
    max_bytes: int = 500_000,
) -> Optional[str]:
    """
    Fetch `url` and return the main article text extracted by trafilatura.
    Returns None on any error (network, timeout, extraction failure).
    Applies timeout + one retry.
    """
    for attempt in range(2):
        try:
            async with httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=True,
                headers={"User-Agent": _UA, "Accept": _ACCEPT},
            ) as client:
                response = await client.get(url)
                response.raise_for_status()
                raw_bytes = response.content[:max_bytes]
                raw_html = raw_bytes.decode("utf-8", errors="replace")

            # trafilatura is sync — run in thread pool
            text = await asyncio.to_thread(_extract, raw_html, url)
            if text:
                return text.strip()
            return None

        except httpx.TimeoutException:
            if attempt == 0:
                logger.warning("Crawl timeout for %s, retrying...", url)
                await asyncio.sleep(1.5)
            else:
                logger.error("Crawl timeout for %s after retry", url)
                return None
        except Exception as exc:
            logger.error("Crawl failed for %s: %s", url, exc)
            return None

    return None


def _extract(html: str, url: str) -> Optional[str]:
    """Sync trafilatura extraction (called via asyncio.to_thread)."""
    try:
        import trafilatura
        return trafilatura.extract(
            html,
            url=url,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
            favor_precision=False,
        )
    except Exception as exc:
        logger.error("trafilatura extraction failed for %s: %s", url, exc)
        return None
