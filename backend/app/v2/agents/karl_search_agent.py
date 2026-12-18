"""
TraceMind v2 — KARL Iterative Agentic Search & Context Compression
(arXiv:2603.05218).

Implements two key mechanisms from KARL:
  1. Minimalist iterative search-and-refine loop over unified retrieval
     (local Hybrid Retrieval + external Web/GitHub/Paper sources) targeting
     `missing_aspects` identified by the Sufficiency Gate.
  2. Deterministic Trajectory Context Compression: when accumulated evidence
     exceeds `compression_char_threshold`, compresses earlier retrieved chunks
     into concise, citation-preserving fact bullets so long-horizon reasoning
     stays inside token budget.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from app.v2.config_loader import V2Config, get_v2_config
from app.v2.llm_client import chat_completion, chat_completion_json
from app.v2.sources.source_adapter import SourceResult

logger = logging.getLogger(__name__)

_COMPRESS_SYSTEM = """You are a KARL Trajectory Compressor.
Condense the retrieved research snippets into dense, strictly factual bullet points.
Preserve concrete numbers, entity names, definitions, and source URLs. Do NOT invent claims."""

_REFINE_SYSTEM = """You are a KARL Agentic Search controller.
Given the original topic, missing aspects, and compressed notes gathered so far, decide whether enough evidence is collected or emit 1-2 targeted follow-up search queries.
Respond ONLY with valid JSON:
{
  "done": true | false,
  "follow_up_queries": ["<query 1>", "<query 2>"],
  "reasoning": "<one sentence>"
}"""


@dataclass
class KARLResearchResult:
    sources: list[SourceResult] = field(default_factory=list)
    compressed_notes: str = ""
    steps_executed: int = 0
    compression_triggered: bool = False


async def compress_trajectory_notes(
    sources: list[SourceResult],
    existing_notes: str = "",
    *,
    cfg: Optional[V2Config] = None,
) -> str:
    """Compress accumulated retrieved sources into a compact factual summary."""
    if not sources:
        return existing_notes
    if cfg is None:
        cfg = get_v2_config()

    raw_block = "\n".join(
        f"- [{s.source_type}] {s.title} ({s.url}): {(s.full_text or s.snippet)[:450]}"
        for s in sources[:12]
    )
    if existing_notes:
        raw_block = f"Prior compressed notes:\n{existing_notes}\n\nNew evidence:\n{raw_block}"

    if cfg.openrouter_api_key or cfg.groq_api_key:
        try:
            summary = await chat_completion(
                [
                    {"role": "system", "content": _COMPRESS_SYSTEM},
                    {"role": "user", "content": raw_block[:6500]},
                ],
                model=cfg.llm.cheap_model,
                max_tokens=450,
                temperature=0.1,
                cfg=cfg,
            )
            if summary.strip():
                return summary.strip()
        except Exception as exc:
            logger.warning("KARL trajectory compression LLM failed, using extractive fallback: %s", exc)

    # Extractive fallback
    lines = [existing_notes] if existing_notes else []
    for s in sources[:8]:
        snippet = (s.full_text or s.snippet)[:200].replace("\n", " ")
        lines.append(f"- {s.title} ({s.url}): {snippet}")
    return "\n".join(lines)


async def run_karl_research_loop(
    topic: str,
    *,
    initial_queries: list[str],
    missing_aspects: list[str],
    search_fn: Callable[[list[str]], Any],
    max_steps: int = 2,
    compression_char_threshold: int = 5500,
    cfg: Optional[V2Config] = None,
) -> KARLResearchResult:
    """
    Execute KARL's bounded iterative search + trajectory compression loop.

    `search_fn(queries)` is an async callable returning `list[SourceResult]`.
    """
    if cfg is None:
        cfg = get_v2_config()

    all_sources: list[SourceResult] = []
    seen_urls: set[str] = set()
    compressed_notes = ""
    compression_triggered = False
    steps_executed = 0

    pending_queries = list(dict.fromkeys([*missing_aspects, *initial_queries]))[:4]
    if not pending_queries:
        pending_queries = [topic]

    for step in range(1, max(1, max_steps) + 1):
        steps_executed = step
        try:
            batch = await search_fn(pending_queries)
        except Exception as exc:
            logger.warning("KARL search step %d failed: %s", step, exc)
            batch = []

        new_sources: list[SourceResult] = []
        for src in batch:
            key = src.url or src.title
            if key and key not in seen_urls:
                seen_urls.add(key)
                all_sources.append(src)
                new_sources.append(src)

        accumulated_chars = sum(len(s.full_text or s.snippet) for s in all_sources)
        if accumulated_chars >= compression_char_threshold and new_sources:
            compressed_notes = await compress_trajectory_notes(
                new_sources,
                existing_notes=compressed_notes,
                cfg=cfg,
            )
            compression_triggered = True

        if step >= max_steps:
            break

        # Ask KARL controller whether another refinement hop is needed
        if cfg.openrouter_api_key or cfg.groq_api_key:
            evidence_preview = compressed_notes or "\n".join(
                f"- {s.title}: {s.snippet[:160]}" for s in all_sources[:6]
            )
            try:
                decision = await chat_completion_json(
                    [
                        {"role": "system", "content": _REFINE_SYSTEM},
                        {
                            "role": "user",
                            "content": (
                                f"Topic: {topic}\n"
                                f"Missing aspects: {missing_aspects}\n"
                                f"Evidence gathered ({len(all_sources)} sources):\n{evidence_preview[:2500]}"
                            ),
                        },
                    ],
                    model=cfg.llm.cheap_model,
                    max_tokens=200,
                    temperature=0.1,
                    cfg=cfg,
                )
                if decision.get("done", False) and len(all_sources) >= 2:
                    break
                follow_ups = [str(q).strip() for q in decision.get("follow_up_queries", []) if str(q).strip()]
                if follow_ups:
                    pending_queries = follow_ups[:3]
                    continue
            except Exception as exc:
                logger.warning("KARL controller step %d failed: %s", step, exc)
                break
        elif len(all_sources) >= 3:
            break

        # Deterministic refinement fallback if no follow-ups generated
        await asyncio.sleep(0)
        break

    if not compressed_notes and all_sources:
        compressed_notes = await compress_trajectory_notes(all_sources[:6], cfg=cfg)

    return KARLResearchResult(
        sources=all_sources,
        compressed_notes=compressed_notes,
        steps_executed=steps_executed,
        compression_triggered=compression_triggered,
    )
