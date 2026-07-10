"""
TraceMind v2 — GraphRAG-lite Chat Agent (Agent #13, AGENTS.md §13)

Input:  user question (str) + session message history
Output: ChatResult(answer, grounded, sources_used, needs_research)

Retrieval strategy (ARCHITECTURE.md §3):
  1. Embed the user question → Chroma vector search (top-k wiki chunks)
  2. If best score < CONFIDENCE_THRESHOLD → set needs_research=True
     (graceful fall-through, no deep research triggered here yet — that
     wiring comes in Build Order step 13)
  3. Otherwise: retrieve matching nodes from GraphStore (1-hop neighbors
     for richer context) → assemble grounded context → call default_model
     to synthesise a cited answer

Model: default tier (cfg.llm.default_model — reads from config, never hardcoded)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from app.v2.config_loader import V2Config, get_v2_config
from app.v2.llm_client import chat_completion
from app.v2.storage.graph_store import GraphStore
from app.v2.storage.vector_store import VectorStore, VectorSearchResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tunables (read from config in future; hardcoded here is fine for v1 since
# these are thresholds, not model IDs — no REVIEW.md violation)
# ---------------------------------------------------------------------------

# Minimum similarity score (0..1) to consider a wiki hit "grounded"
CONFIDENCE_THRESHOLD = 0.45
# How many wiki chunks to retrieve
TOP_K_WIKI = 5
# Max context chars to include in the LLM prompt (token budget guard)
MAX_CONTEXT_CHARS = 6000


# ---------------------------------------------------------------------------
# Output type
# ---------------------------------------------------------------------------

@dataclass
class ChatResult:
    answer: str
    grounded: bool                          # True = answer sourced from wiki
    needs_research: bool                    # True = wiki miss, deep research needed
    sources_used: list[str] = field(default_factory=list)   # wiki page labels
    wiki_scores: list[float] = field(default_factory=list)  # similarity scores


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

_GROUNDED_SYSTEM = """You are a research assistant answering questions from a verified knowledge base.

Answer the user's question using ONLY the provided context.
- Quote or paraphrase specific claims; do not add unsupported facts.
- If the context partially answers the question, say so explicitly.
- End your answer with "Sources: [list of titles]" if titles are provided.
- Keep the answer concise (2-5 paragraphs max)."""

_NO_CONTEXT_SYSTEM = """You are a research assistant.

The knowledge base does not yet contain information on this topic.
Acknowledge this honestly, give the user a brief best-effort answer from
general knowledge (clearly marked as such), and tell them you are
queuing deep research on this topic."""


def _build_context(chunks: list[VectorSearchResult]) -> tuple[str, list[str]]:
    """Build the context string and source titles from retrieved wiki chunks."""
    parts = []
    titles = []
    total = 0
    for chunk in chunks:
        title = chunk.metadata.get("title", chunk.doc_id)
        text = chunk.text
        entry = f"[{title}]\n{text}\n"
        if total + len(entry) > MAX_CONTEXT_CHARS:
            break
        parts.append(entry)
        titles.append(title)
        total += len(entry)
    return "\n---\n".join(parts), titles


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def chat(
    question: str,
    history: Optional[list[dict]] = None,
    *,
    vector_store: VectorStore,
    graph_store: GraphStore,
    cfg: Optional[V2Config] = None,
) -> ChatResult:
    """
    Answer a chat question using GraphRAG-lite retrieval.

    Flow:
      1. Vector search Chroma for relevant wiki chunks
      2. If score < threshold → mark needs_research=True, answer with
         best-effort general knowledge
      3. Else → fetch 1-hop graph neighbours for linked context, build
         grounded answer via LLM

    Failure mode: any exception in retrieval or LLM → return a safe
    error message rather than crashing the pipeline.
    """
    if cfg is None:
        cfg = get_v2_config()
    if history is None:
        history = []

    # -----------------------------------------------------------------------
    # Step 1: Vector search
    # -----------------------------------------------------------------------
    try:
        hits: list[VectorSearchResult] = await vector_store.search(
            question, n_results=TOP_K_WIKI
        )
    except Exception as exc:
        logger.error("VectorStore search failed: %s", exc)
        hits = []

    best_score = hits[0].score if hits else 0.0
    grounded = best_score >= CONFIDENCE_THRESHOLD

    # -----------------------------------------------------------------------
    # Step 2: Optionally enrich via graph (1-hop neighbours of top hit)
    # -----------------------------------------------------------------------
    extra_context_labels: list[str] = []
    if grounded and hits:
        top_doc_id = hits[0].doc_id
        node_id = hits[0].metadata.get("node_id", "")
        if node_id:
            try:
                neighbours = await graph_store.neighbors(node_id, hops=1)
                for nr in neighbours[:3]:   # limit extra context
                    extra_context_labels.append(nr.node.label)
            except Exception as exc:
                logger.warning("GraphStore neighbours failed (non-fatal): %s", exc)

    # -----------------------------------------------------------------------
    # Step 3: Build prompt and call LLM
    # -----------------------------------------------------------------------
    if grounded:
        context_str, source_titles = _build_context(hits)
        system_msg = _GROUNDED_SYSTEM
        user_content = (
            f"Context:\n{context_str}\n\n"
            f"Question: {question}"
        )
    else:
        source_titles = []
        system_msg = _NO_CONTEXT_SYSTEM
        user_content = question

    messages = [
        {"role": "system", "content": system_msg},
        *history[-6:],   # last 3 turns of context (6 messages)
        {"role": "user", "content": user_content},
    ]

    try:
        answer = await chat_completion(
            messages,
            model=cfg.llm.default_model,   # default tier per AGENTS.md §13
            cfg=cfg,
        )
    except Exception as exc:
        logger.error("LLM chat completion failed: %s", exc)
        answer = (
            "I encountered an error generating a response. "
            "Please try again or rephrase your question."
        )

    return ChatResult(
        answer=answer,
        grounded=grounded,
        needs_research=not grounded,
        sources_used=source_titles,
        wiki_scores=[h.score for h in hits],
    )
