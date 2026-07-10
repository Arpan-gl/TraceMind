"""
TraceMind v2 — Wiki Generator (Agent #9, AGENTS.md §9)

Input:  list[ProcessedChunk] + topic
Output: WikiDraft(title, sections: list[WikiSection])

Assembles a structured wiki-style article from the chunks extracted
during the processing pipeline.  The model is given the top-N chunks
(by relevance to topic) as context and asked to produce a structured,
cited draft.

Model: default tier (cfg.llm.default_model)
Token budget: context is capped at MAX_CONTEXT_CHARS before calling LLM.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from app.v2.agents.processor import ProcessedChunk
from app.v2.config_loader import V2Config, get_v2_config
from app.v2.llm_client import chat_completion_json

logger = logging.getLogger(__name__)

MAX_CONTEXT_CHARS = 8000   # hard cap — keeps prompt within model context
MAX_CHUNKS_IN_PROMPT = 8   # number of chunks to include (top by content richness)


# ---------------------------------------------------------------------------
# Domain types
# ---------------------------------------------------------------------------

@dataclass
class WikiSection:
    heading: str
    content: str
    sources: list[str] = field(default_factory=list)   # source URLs cited


@dataclass
class WikiDraft:
    topic: str
    title: str
    summary: str            # 2-3 sentence lead paragraph
    sections: list[WikiSection]
    revision: int = 0       # incremented by Reviewer/Writer loop


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_WIKI_SYSTEM = """You are a research wiki author creating a well-structured encyclopedia-style article.

Given a research topic and a set of source chunks, produce a structured wiki article.

Respond ONLY with valid JSON:
{
  "title": "<article title>",
  "summary": "<2-3 sentence lead paragraph>",
  "sections": [
    {
      "heading": "<section heading>",
      "content": "<section content, 2-5 paragraphs>",
      "sources": ["<url1>", "<url2>"]
    }
  ]
}

Rules:
- Create 3-5 sections covering different aspects of the topic.
- Every factual claim should be traceable to the provided sources.
- Use an encyclopedic, neutral tone.
- Do not include information not present in the source chunks.
- Each section should have at least one source URL.
- The title should be specific and descriptive."""


def _build_context(chunks: list[ProcessedChunk]) -> str:
    """Build a compact context string from the top chunks."""
    # Sort by content richness (longer text = more information)
    sorted_chunks = sorted(chunks, key=lambda c: len(c.text), reverse=True)
    parts = []
    total = 0
    for chunk in sorted_chunks[:MAX_CHUNKS_IN_PROMPT]:
        entry = f"[Source: {chunk.source_url}]\n{chunk.text}\n"
        if total + len(entry) > MAX_CONTEXT_CHARS:
            break
        parts.append(entry)
        total += len(entry)
    return "\n---\n".join(parts)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def generate_wiki(
    topic: str,
    chunks: list[ProcessedChunk],
    *,
    cfg: Optional[V2Config] = None,
) -> WikiDraft:
    """
    Generate an initial wiki draft from processed chunks.

    Falls back to a minimal placeholder draft if LLM fails, so the
    Reviewer/Writer loop can still run.
    """
    if cfg is None:
        cfg = get_v2_config()

    context = _build_context(chunks)
    if not context:
        logger.warning("Wiki Generator: no context chunks — producing empty draft")
        return WikiDraft(
            topic=topic,
            title=f"Research: {topic}",
            summary="No content was available to generate a wiki article.",
            sections=[],
        )

    messages = [
        {"role": "system", "content": _WIKI_SYSTEM},
        {
            "role": "user",
            "content": f"Research topic: {topic}\n\nSource chunks:\n{context}",
        },
    ]

    try:
        parsed = await chat_completion_json(
            messages,
            model=cfg.llm.default_model,
            max_tokens=2048,
            temperature=0.3,
            cfg=cfg,
        )
        sections = [
            WikiSection(
                heading=str(s.get("heading", "Section")),
                content=str(s.get("content", "")),
                sources=list(s.get("sources", [])),
            )
            for s in parsed.get("sections", [])
        ]
        return WikiDraft(
            topic=topic,
            title=str(parsed.get("title", f"Research: {topic}")),
            summary=str(parsed.get("summary", "")),
            sections=sections,
        )
    except Exception as exc:
        logger.error("Wiki Generator LLM failed: %s", exc)
        return WikiDraft(
            topic=topic,
            title=f"Research: {topic}",
            summary="(wiki generation failed — see logs)",
            sections=[],
        )
