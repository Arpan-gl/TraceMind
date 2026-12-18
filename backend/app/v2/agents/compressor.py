"""
TraceMind v2 — Compressor (Agent #6, AGENTS.md §6)

Input:  "rest" sources from the Ranker (not fully scraped)
Output: list[CompressedSource] — 2-4 sentence summary per source

Model: cheap tier (cfg.llm.cheap_model)
Processes sources concurrently (asyncio.gather) with a concurrency limiter
to avoid overwhelming the API rate limit.
Timeout + retry via llm_client.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Optional

from app.v2.agents.ranker import ScoredResult
from app.v2.config_loader import V2Config, get_v2_config
from app.v2.llm_client import chat_completion

logger = logging.getLogger(__name__)

# Max concurrent summarisation calls (rate-limit guard)
_MAX_CONCURRENT = 4

_COMPRESS_SYSTEM = """You are a research assistant. Summarise the following source
in 2-4 sentences. Focus on the key claim or finding. Do not add information not
in the source. Be specific and factual."""


# ---------------------------------------------------------------------------
# Output type
# ---------------------------------------------------------------------------

@dataclass
class CompressedSource:
    url: str
    title: str
    source_type: str
    summary: str           # 2-4 sentence LLM summary
    combined_score: float  # carried from Ranker for downstream use


# ---------------------------------------------------------------------------
# Per-source compression
# ---------------------------------------------------------------------------

async def _compress_one(
    scored: ScoredResult,
    *,
    cfg: V2Config,
    semaphore: asyncio.Semaphore,
) -> CompressedSource:
    """Summarise a single source. Falls back to snippet on any failure."""
    source = scored.source

    # Use full_text if available (pre-fetched), else snippet
    content = source.full_text or source.snippet
    if not content:
        content = f"{source.title}: (no content available)"

    messages = [
        {"role": "system", "content": _COMPRESS_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Title: {source.title}\n"
                f"URL: {source.url}\n"
                f"Content:\n{content[:2000]}"   # token budget guard
            ),
        },
    ]

    async with semaphore:
        try:
            summary = await chat_completion(
                messages,
                model=cfg.llm.cheap_model,   # cheap tier per AGENTS.md §6
                max_tokens=200,
                temperature=0.2,
                cfg=cfg,
            )
        except Exception as exc:
            logger.error("Compressor failed for %s: %s", source.url, exc)
            # Graceful fallback: use snippet as summary
            summary = source.snippet[:400] or "(no summary available)"

    return CompressedSource(
        url=source.url,
        title=source.title,
        source_type=source.source_type,
        summary=summary.strip(),
        combined_score=scored.combined_score,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def compress_sources(
    rest_sources: list[ScoredResult],
    *,
    cfg: Optional[V2Config] = None,
) -> list[CompressedSource]:
    """
    Summarise all 'rest' sources concurrently (up to _MAX_CONCURRENT at once).

    Args:
        rest_sources: sources NOT in the top-k (from RankerResult.rest)
        cfg:          V2Config (uses get_v2_config() if not provided)

    Returns:
        list[CompressedSource] in the same order as input.
        Empty list if input is empty.
    """
    if cfg is None:
        cfg = get_v2_config()

    if not rest_sources:
        return []

    semaphore = asyncio.Semaphore(_MAX_CONCURRENT)
    tasks = [
        _compress_one(s, cfg=cfg, semaphore=semaphore)
        for s in rest_sources
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    compressed = []
    for item, scored in zip(results, rest_sources):
        if isinstance(item, Exception):
            # Fallback: use snippet directly (never drop a source entirely)
            compressed.append(CompressedSource(
                url=scored.source.url,
                title=scored.source.title,
                source_type=scored.source.source_type,
                summary=scored.source.snippet[:400] or "(compression failed)",
                combined_score=scored.combined_score,
            ))
        else:
            compressed.append(item)

    return compressed
