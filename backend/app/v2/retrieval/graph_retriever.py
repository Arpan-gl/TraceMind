"""
TraceMind v2 — Graph Retriever (Pipeline Stage 3b).

Searches SQLiteGraphStore nodes matching the query & extracted entities, runs
1-to-2 hop BFS neighborhood traversal to uncover studied topics, related
concepts, and source summaries, and emits RetrievedCandidate objects for RRF.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from app.v2.retrieval.rrf_fusion import RetrievedCandidate
from app.v2.storage.graph_store import GraphStore, Node

logger = logging.getLogger(__name__)


def _matches_user(node: Node, user_id: Optional[str]) -> bool:
    if not user_id:
        return True
    node_user = str(node.properties.get("user_id", "")).strip()
    # Global/shared knowledge nodes (no user_id) or nodes owned by this user match
    return not node_user or node_user == user_id


def _node_to_text(node: Node, neighbor_labels: list[str], edge_notes: list[str]) -> str:
    props = node.properties or {}
    parts = [f"Topic/Entity: {node.label} ({node.node_type})"]
    if props.get("topic"):
        parts.append(f"Studied Topic: {props['topic']}")
    if props.get("summary"):
        parts.append(f"Summary: {props['summary']}")
    if props.get("content_preview"):
        parts.append(f"Notes: {props['content_preview']}")
    if neighbor_labels:
        parts.append("Connected Concepts: " + ", ".join(neighbor_labels[:8]))
    if edge_notes:
        parts.append("Relations: " + "; ".join(edge_notes[:6]))
    return "\n".join(parts)


async def retrieve_from_graph(
    queries: list[str],
    entities: list[str],
    *,
    graph_store: GraphStore,
    user_id: Optional[str] = None,
    hops: int = 2,
    limit: int = 12,
) -> list[RetrievedCandidate]:
    """
    Retrieve knowledge-graph nodes and 1-2 hop neighborhood subgraphs as ranked
    RetrievedCandidate objects.
    """
    search_terms: list[str] = []
    seen_terms: set[str] = set()
    for term in [*entities, *queries]:
        cleaned = term.strip()
        if cleaned and cleaned.lower() not in seen_terms:
            seen_terms.add(cleaned.lower())
            search_terms.append(cleaned)

    # Also inspect token fragments of queries so multi-word queries match node labels
    for q in queries[:2]:
        for tok in q.split():
            tok_clean = tok.strip("?,.;:\"'()").lower()
            if len(tok_clean) >= 4 and tok_clean not in seen_terms:
                seen_terms.add(tok_clean)
                search_terms.append(tok_clean)

    node_hits: dict[str, tuple[Node, float]] = {}
    for term in search_terms[:10]:
        try:
            results = await graph_store.search_nodes(term, limit=8)
            for res in results:
                if not _matches_user(res.node, user_id):
                    continue
                existing = node_hits.get(res.node.node_id)
                score = float(res.score)
                if term.lower() in res.node.label.lower():
                    score = max(score, 0.95)
                if existing is None or score > existing[1]:
                    node_hits[res.node.node_id] = (res.node, score)
        except Exception as exc:
            logger.warning("GraphRetriever search_nodes failed for %r: %s", term, exc)

    if not node_hits:
        return []

    # Sort seed nodes and expand 1-2 hop neighborhoods
    sorted_seeds = sorted(node_hits.values(), key=lambda item: -item[1])[:limit]
    candidates: list[RetrievedCandidate] = []

    for rank_idx, (seed_node, seed_score) in enumerate(sorted_seeds, start=1):
        neighbor_labels: list[str] = []
        edge_notes: list[str] = []
        try:
            neighbors = await graph_store.neighbors(seed_node.node_id, hops=hops)
            for nr in neighbors[:10]:
                if _matches_user(nr.node, user_id):
                    neighbor_labels.append(nr.node.label)
            edges = await graph_store.get_edges(seed_node.node_id, direction="both")
            for edge in edges[:6]:
                edge_notes.append(f"{edge.source_id} -[{edge.relation}]-> {edge.target_id}")
        except Exception as exc:
            logger.warning("GraphRetriever traversal failed for %s: %s", seed_node.node_id, exc)

        props: dict[str, Any] = dict(seed_node.properties or {})
        text = _node_to_text(seed_node, neighbor_labels, edge_notes)
        topic = str(props.get("topic") or seed_node.label)
        source_url = str(props.get("source_url") or f"graph://{seed_node.node_id}")
        source_type = str(props.get("source_type") or "graph_node")
        graph_ctx = ", ".join(neighbor_labels[:6])

        candidates.append(
            RetrievedCandidate(
                doc_id=f"graph_{seed_node.node_id}",
                text=text,
                title=seed_node.label,
                topic=topic,
                source_url=source_url,
                source_type=source_type,
                channel="graph",
                rank=rank_idx,
                raw_score=min(1.0, seed_score),
                metadata={**props, "node_id": seed_node.node_id, "node_type": seed_node.node_type},
                node_id=seed_node.node_id,
                graph_context=graph_ctx,
            )
        )

    return candidates
