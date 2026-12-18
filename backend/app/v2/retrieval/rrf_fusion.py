"""
TraceMind v2 — Retrieval Domain Types & Weighted RRF Fusion (Stages 3-4).

Shared candidate representation across Vector, Graph, and BM25 retrievers, plus
weighted Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class RetrievedCandidate:
    """Single candidate returned by Vector, Graph, or BM25 retrieval."""

    doc_id: str
    text: str
    title: str
    topic: str
    source_url: str
    source_type: str
    channel: str            # "vector" | "graph" | "bm25"
    rank: int               # 1-based rank within that query/channel list
    raw_score: float        # native channel score (0..1)
    metadata: dict[str, Any] = field(default_factory=dict)
    node_id: str = ""
    graph_context: str = ""


@dataclass
class FusedCandidate:
    """Candidate after weighted Reciprocal Rank Fusion across channels."""

    doc_id: str
    text: str
    title: str
    topic: str
    source_url: str
    source_type: str
    rrf_score: float
    best_raw_score: float
    channels: list[str] = field(default_factory=list)
    channel_ranks: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    node_id: str = ""
    graph_context: str = ""


DEFAULT_CHANNEL_WEIGHTS: dict[str, float] = {
    "vector": 1.0,
    "graph": 1.05,
    "bm25": 1.0,
}


def rrf_fuse(
    ranked_lists: list[list[RetrievedCandidate]],
    *,
    k: int = 60,
    channel_weights: Optional[dict[str, float]] = None,
) -> list[FusedCandidate]:
    """
    Fuse multiple ranked candidate lists using Weighted Reciprocal Rank Fusion:
        RRF(d) = sum_{list} weight(channel) / (k + rank)
    """
    weights = channel_weights or DEFAULT_CHANNEL_WEIGHTS
    by_id: dict[str, FusedCandidate] = {}

    for rlist in ranked_lists:
        for rank_idx, item in enumerate(rlist, start=1):
            rank = item.rank if item.rank > 0 else rank_idx
            weight = float(weights.get(item.channel, 1.0))
            contrib = weight / (k + rank)

            existing = by_id.get(item.doc_id)
            if existing is None:
                by_id[item.doc_id] = FusedCandidate(
                    doc_id=item.doc_id,
                    text=item.text,
                    title=item.title,
                    topic=item.topic,
                    source_url=item.source_url,
                    source_type=item.source_type,
                    rrf_score=contrib,
                    best_raw_score=item.raw_score,
                    channels=[item.channel],
                    channel_ranks={item.channel: rank},
                    metadata=dict(item.metadata),
                    node_id=item.node_id,
                    graph_context=item.graph_context,
                )
            else:
                existing.rrf_score += contrib
                existing.best_raw_score = max(existing.best_raw_score, item.raw_score)
                if item.channel not in existing.channels:
                    existing.channels.append(item.channel)
                prev_rank = existing.channel_ranks.get(item.channel)
                if prev_rank is None or rank < prev_rank:
                    existing.channel_ranks[item.channel] = rank
                if item.graph_context and not existing.graph_context:
                    existing.graph_context = item.graph_context
                if item.node_id and not existing.node_id:
                    existing.node_id = item.node_id
                if len(item.text) > len(existing.text):
                    existing.text = item.text

    fused = list(by_id.values())
    fused.sort(key=lambda c: (-c.rrf_score, -c.best_raw_score))
    return fused
