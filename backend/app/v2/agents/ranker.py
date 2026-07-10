"""
TraceMind v2 — Ranker (Agent #5, AGENTS.md §5)

Input:  all candidate sources across all sub-questions (list[SourceResult])
Output: RankerResult(top_k, rest)
  top_k  → sources to be fully scraped (crawl_url for full text)
  rest   → sources to be summarised only (cheaper, fewer tokens)

Scoring (per ARCHITECTURE.md §3.3):
  score = α·relevance + β·recency + γ·source_type_weight

  relevance  : LLM-scored (cheap_model, batched — one call for all sources)
  recency    : derived from source metadata.published date
  source_type: web=0.7, paper=1.0, github=0.8, second_brain=0.9

Model: cheap tier (batched scoring per AGENTS.md §5)
Timeout + retry via llm_client.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from app.v2.config_loader import V2Config, get_v2_config
from app.v2.llm_client import chat_completion_json
from app.v2.sources.source_adapter import SourceResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Scoring weights (ASSUMPTION: tunable in future config; fine as constants v1)
# ---------------------------------------------------------------------------

_SOURCE_TYPE_WEIGHT = {
    "paper":        1.0,
    "github":       0.8,
    "second_brain": 0.9,
    "web":          0.7,
}
_ALPHA = 0.5    # relevance weight
_BETA  = 0.2    # recency weight
_GAMMA = 0.3    # source type weight

# Seconds in a year (for recency decay)
_ONE_YEAR_SECS = 365 * 24 * 3600


# ---------------------------------------------------------------------------
# Output type
# ---------------------------------------------------------------------------

@dataclass
class ScoredResult:
    source: SourceResult
    relevance_score: float    # 0..1 from LLM
    recency_score:  float     # 0..1 from date
    type_score:     float     # from source type weight table
    combined_score: float     # weighted sum


@dataclass
class RankerResult:
    top_k:  list[ScoredResult]   # fully scraped in next step
    rest:   list[ScoredResult]   # summarised only
    all_ranked: list[ScoredResult]  # full ordered list for audit


# ---------------------------------------------------------------------------
# Recency scoring
# ---------------------------------------------------------------------------

def _recency_score(metadata: dict) -> float:
    """
    Return a 0..1 score based on how recent the source is.
    Score = 1.0 if published within 1 year, decays linearly to 0 at 3 years.
    Sources with no date get a neutral score of 0.5.
    """
    published = metadata.get("published", "")
    if not published:
        return 0.5
    try:
        if len(published) == 10:   # YYYY-MM-DD
            dt = datetime.strptime(published, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        else:
            dt = datetime.fromisoformat(published.replace("Z", "+00:00"))
        age_secs = (datetime.now(tz=timezone.utc) - dt).total_seconds()
        # Clamp: 0 (3+ years old) to 1.0 (published today)
        return max(0.0, 1.0 - age_secs / (3 * _ONE_YEAR_SECS))
    except (ValueError, OSError):
        return 0.5


# ---------------------------------------------------------------------------
# LLM relevance scoring
# ---------------------------------------------------------------------------

_SCORE_SYSTEM = """You are a research relevance scorer.

Given a research topic and a list of sources, score each source's relevance
to the topic on a scale of 0.0 to 1.0.

Respond ONLY with valid JSON:
{"scores": [<float>, <float>, ...]}

The scores array must have the SAME length as the sources array.
Score 0.9-1.0: directly and deeply relevant.
Score 0.6-0.8: partially relevant or useful background.
Score 0.3-0.5: tangentially related.
Score 0.0-0.2: not relevant."""


async def _llm_relevance_scores(
    topic: str,
    sources: list[SourceResult],
    *,
    cfg: V2Config,
) -> list[float]:
    """
    Get relevance scores for all sources in a single LLM call.
    Falls back to raw_score (or 0.5) if the LLM call fails.
    """
    if not sources:
        return []

    # Build a compact source list to keep tokens low
    source_list = "\n".join(
        f"{i+1}. [{s.source_type}] {s.title}: {s.snippet[:150]}"
        for i, s in enumerate(sources)
    )

    messages = [
        {"role": "system", "content": _SCORE_SYSTEM},
        {"role": "user", "content": f"Topic: {topic}\n\nSources:\n{source_list}"},
    ]

    try:
        parsed = await chat_completion_json(
            messages,
            model=cfg.llm.cheap_model,   # cheap tier per AGENTS.md §5
            max_tokens=256,
            temperature=0.0,
            cfg=cfg,
        )
        scores = parsed.get("scores", [])
        if len(scores) == len(sources):
            return [max(0.0, min(1.0, float(s))) for s in scores]
        # Length mismatch — pad/truncate
        scores = (list(scores) + [0.5] * len(sources))[:len(sources)]
        return [max(0.0, min(1.0, float(s))) for s in scores]
    except Exception as exc:
        logger.error("Ranker LLM scoring failed, using raw scores: %s", exc)
        fallback = [s.raw_score for s in sources]
        # Normalise raw scores to 0..1
        max_raw = max(fallback, default=1.0) or 1.0
        return [min(1.0, r / max_raw) for r in fallback]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def rank_sources(
    topic: str,
    sources: list[SourceResult],
    *,
    top_k: int = 5,
    cfg: Optional[V2Config] = None,
) -> RankerResult:
    """
    Score and rank all candidate sources.

    Args:
        topic:   the research topic (used for LLM relevance scoring)
        sources: flat list from all SourceAdapters
        top_k:   how many sources to designate for full scraping
        cfg:     V2Config (uses get_v2_config() if not provided)

    Returns:
        RankerResult with top_k (for crawl) and rest (for summary).
    """
    if cfg is None:
        cfg = get_v2_config()

    if not sources:
        return RankerResult(top_k=[], rest=[], all_ranked=[])

    # Deduplicate by URL before scoring
    seen_urls: set[str] = set()
    unique: list[SourceResult] = []
    for s in sources:
        if s.url and s.url not in seen_urls:
            seen_urls.add(s.url)
            unique.append(s)

    # Score all sources in one LLM call
    rel_scores = await _llm_relevance_scores(topic, unique, cfg=cfg)

    scored: list[ScoredResult] = []
    for source, rel in zip(unique, rel_scores):
        rec  = _recency_score(source.metadata)
        typ  = _SOURCE_TYPE_WEIGHT.get(source.source_type, 0.7)
        combined = _ALPHA * rel + _BETA * rec + _GAMMA * typ
        scored.append(ScoredResult(
            source=source,
            relevance_score=rel,
            recency_score=rec,
            type_score=typ,
            combined_score=combined,
        ))

    # Sort descending by combined score
    scored.sort(key=lambda x: x.combined_score, reverse=True)

    top_k_clamped = min(top_k, len(scored))
    return RankerResult(
        top_k=scored[:top_k_clamped],
        rest=scored[top_k_clamped:],
        all_ranked=scored,
    )
