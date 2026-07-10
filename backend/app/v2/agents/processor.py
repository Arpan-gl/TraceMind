"""
TraceMind v2 — Processing Pipeline (Agent #7, AGENTS.md §7)

Input:  top-k SourceResults (with full_text) + CompressedSources (rest)
Output: list[ProcessedChunk] — ready for Graph Builder ingestion

Pipeline per source:
  1. Get text — full_text (top-k) or summary (rest)
  2. Chunk into ~MAX_CHUNK_WORDS-word segments with OVERLAP_WORDS overlap
  3. Content-hash deduplication across all chunks
  4. Entity + relation extraction via LLM (default_model, batched per chunk)
  5. Return ProcessedChunk(chunk_id, text, metadata, entities, relations)

Entity types tracked (subset matching GraphStore node types per ARCHITECTURE.md §6):
  Concept, Technology, Person, Organization, Paper, Event

Relation types:
  RELATED_TO, PART_OF, CREATED_BY, CITED_BY, USED_IN, CONTRASTS_WITH

Model: default tier (cfg.llm.default_model) — entity extraction needs stronger
       reasoning to avoid hallucinating relations.
Concurrency: asyncio.gather with semaphore (_MAX_CONCURRENT=4).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from app.v2.agents.compressor import CompressedSource
from app.v2.config_loader import V2Config, get_v2_config
from app.v2.llm_client import chat_completion_json
from app.v2.sources.source_adapter import SourceResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tunables (thresholds, not model IDs — no REVIEW.md violation)
# ---------------------------------------------------------------------------

MAX_CHUNK_WORDS = 400     # target chunk size
OVERLAP_WORDS   = 50      # word overlap between consecutive chunks
_MAX_CONCURRENT = 4       # max parallel LLM calls for entity extraction

VALID_ENTITY_TYPES = frozenset({
    "Concept", "Technology", "Person", "Organization", "Paper", "Event",
})
VALID_RELATION_TYPES = frozenset({
    "RELATED_TO", "PART_OF", "CREATED_BY", "CITED_BY", "USED_IN", "CONTRASTS_WITH",
})


# ---------------------------------------------------------------------------
# Output types
# ---------------------------------------------------------------------------

@dataclass
class ExtractedEntity:
    label: str          # e.g. "Rust", "Andrej Karpathy"
    entity_type: str    # one of VALID_ENTITY_TYPES
    confidence: float   # 0..1


@dataclass
class ExtractedRelation:
    source_label: str
    relation_type: str  # one of VALID_RELATION_TYPES
    target_label: str
    confidence: float   # 0..1


@dataclass
class ProcessedChunk:
    chunk_id: str           # SHA-256 of text content
    text: str
    source_url: str
    source_type: str        # "web" | "github" | "paper" | etc.
    chunk_index: int        # position within the source doc
    metadata: dict = field(default_factory=dict)
    entities: list[ExtractedEntity] = field(default_factory=list)
    relations: list[ExtractedRelation] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def _chunk_text(text: str, *, max_words: int = MAX_CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    """
    Split text into overlapping word-count chunks.
    Tries to break at sentence boundaries when possible.
    """
    # Normalise whitespace
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunk_words = words[start:end]
        chunk = " ".join(chunk_words)
        chunks.append(chunk)
        if end == len(words):
            break
        start = end - overlap  # overlap with previous chunk
    return chunks


def _chunk_id(text: str) -> str:
    """SHA-256 hash of chunk text used as a stable, content-addressed ID."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Entity + relation extraction
# ---------------------------------------------------------------------------

_EXTRACT_SYSTEM = """You are an entity and relation extractor for a research knowledge graph.

Given a text chunk, extract named entities and relations between them.

Valid entity types: Concept, Technology, Person, Organization, Paper, Event
Valid relation types: RELATED_TO, PART_OF, CREATED_BY, CITED_BY, USED_IN, CONTRASTS_WITH

Respond ONLY with valid JSON:
{
  "entities": [
    {"label": "<name>", "type": "<EntityType>", "confidence": <0.0-1.0>}
  ],
  "relations": [
    {"source": "<label>", "relation": "<RelationType>", "target": "<label>", "confidence": <0.0-1.0>}
  ]
}

Rules:
- Only extract entities clearly mentioned in the text (no hallucination).
- Confidence: 0.9+ = explicitly named, 0.6-0.9 = clearly implied, <0.6 = uncertain.
- relations must only reference entities you have listed.
- If no entities found, return {"entities": [], "relations": []}.
- Maximum 8 entities and 6 relations per chunk."""


async def _extract_entities(
    chunk: str,
    *,
    cfg: V2Config,
    semaphore: asyncio.Semaphore,
) -> tuple[list[ExtractedEntity], list[ExtractedRelation]]:
    """Extract entities and relations from one text chunk. Returns empty lists on failure."""
    messages = [
        {"role": "system", "content": _EXTRACT_SYSTEM},
        {"role": "user", "content": f"Text:\n{chunk[:1500]}"},  # token budget guard
    ]
    async with semaphore:
        try:
            parsed = await chat_completion_json(
                messages,
                model=cfg.llm.default_model,   # default tier per AGENTS.md §7
                max_tokens=512,
                temperature=0.0,
                cfg=cfg,
            )
        except Exception as exc:
            logger.error("Entity extraction failed (chunk %s): %s", _chunk_id(chunk), exc)
            return [], []

    entities: list[ExtractedEntity] = []
    for e in parsed.get("entities", []):
        etype = str(e.get("type", "Concept"))
        if etype not in VALID_ENTITY_TYPES:
            etype = "Concept"
        entities.append(ExtractedEntity(
            label=str(e.get("label", "")).strip(),
            entity_type=etype,
            confidence=max(0.0, min(1.0, float(e.get("confidence", 0.7)))),
        ))

    relations: list[ExtractedRelation] = []
    entity_labels = {e.label for e in entities}
    for r in parsed.get("relations", []):
        rtype = str(r.get("relation", "RELATED_TO"))
        if rtype not in VALID_RELATION_TYPES:
            rtype = "RELATED_TO"
        src = str(r.get("source", "")).strip()
        tgt = str(r.get("target", "")).strip()
        # Only include relations where both entities exist in our extracted set
        if src in entity_labels and tgt in entity_labels and src != tgt:
            relations.append(ExtractedRelation(
                source_label=src,
                relation_type=rtype,
                target_label=tgt,
                confidence=max(0.0, min(1.0, float(r.get("confidence", 0.7)))),
            ))

    return entities, relations


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def process_sources(
    top_k_sources: list[SourceResult],
    rest_sources: list[CompressedSource],
    *,
    topic: str = "",
    cfg: Optional[V2Config] = None,
) -> list[ProcessedChunk]:
    """
    Process all sources into ProcessedChunks ready for Graph Builder ingestion.

    Args:
        top_k_sources: fully-crawled sources (SourceResult.full_text set)
        rest_sources:  compressed summaries from Compressor
        topic:         research topic (stored in chunk metadata)
        cfg:           V2Config

    Returns:
        list[ProcessedChunk], deduplicated by chunk_id.
    """
    if cfg is None:
        cfg = get_v2_config()

    semaphore = asyncio.Semaphore(_MAX_CONCURRENT)
    seen_chunk_ids: set[str] = set()
    all_tasks = []

    # -----------------------------------------------------------------------
    # Build tasks for top-k sources (chunked full text)
    # -----------------------------------------------------------------------
    for source in top_k_sources:
        text = source.full_text or source.snippet
        if not text:
            continue
        chunks = _chunk_text(text)
        for i, chunk in enumerate(chunks):
            cid = _chunk_id(chunk)
            if cid in seen_chunk_ids:
                continue
            seen_chunk_ids.add(cid)
            meta = {
                **source.metadata,
                "topic": topic,
                "source_url": source.url,
                "source_title": source.title,
                "source_type": source.source_type,
                "chunk_index": i,
                "total_chunks": len(chunks),
            }
            all_tasks.append((cid, chunk, source.url, source.source_type, i, meta))

    # -----------------------------------------------------------------------
    # Build tasks for rest sources (single-chunk summaries)
    # -----------------------------------------------------------------------
    for source in rest_sources:
        text = source.summary
        if not text:
            continue
        cid = _chunk_id(text)
        if cid in seen_chunk_ids:
            continue
        seen_chunk_ids.add(cid)
        meta = {
            "topic": topic,
            "source_url": source.url,
            "source_title": source.title,
            "source_type": source.source_type,
            "chunk_index": 0,
            "total_chunks": 1,
            "compressed": True,
        }
        all_tasks.append((cid, text, source.url, source.source_type, 0, meta))

    if not all_tasks:
        return []

    # -----------------------------------------------------------------------
    # Extract entities concurrently
    # -----------------------------------------------------------------------
    async def process_one(task):
        cid, text, url, stype, idx, meta = task
        entities, relations = await _extract_entities(text, cfg=cfg, semaphore=semaphore)
        return ProcessedChunk(
            chunk_id=cid,
            text=text,
            source_url=url,
            source_type=stype,
            chunk_index=idx,
            metadata=meta,
            entities=entities,
            relations=relations,
        )

    results = await asyncio.gather(*[process_one(t) for t in all_tasks], return_exceptions=True)

    chunks: list[ProcessedChunk] = []
    for item in results:
        if isinstance(item, Exception):
            logger.error("process_one raised unexpectedly: %s", item)
        else:
            chunks.append(item)

    logger.info(
        "Processed %d chunks from %d top-k + %d rest sources (topic=%r)",
        len(chunks), len(top_k_sources), len(rest_sources), topic[:60],
    )
    return chunks
