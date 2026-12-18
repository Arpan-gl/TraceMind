"""
TraceMind v2 — Hybrid Retrieval Pipeline (Diagram 1 Stages 1-8).

Executes:
  1. Query Understanding
  2. Query Expansion / Decomposition
  3. Parallel Vector + Graph + BM25 Retrieval
  4. Weighted Reciprocal Rank Fusion (RRF)
  5. Deduplication
  6. Cross-Encoder Reranking
  7. Evidence Selection
  8. Evidence Sufficiency Gate
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Optional

from app.v2.config_loader import V2Config, get_v2_config
from app.v2.retrieval.graph_retriever import retrieve_from_graph
from app.v2.retrieval.query_expander import ExpandedQuery, expand_query
from app.v2.retrieval.query_understanding import QueryAnalysis, understand_query
from app.v2.retrieval.rerank_and_gate import (
    RerankedCandidate,
    SufficiencyDecision,
    assess_sufficiency,
    deduplicate_candidates,
    rerank_candidates,
    select_evidence,
)
from app.v2.retrieval.rrf_fusion import (
    DEFAULT_CHANNEL_WEIGHTS,
    RetrievedCandidate,
    rrf_fuse,
)
from app.v2.storage.graph_store import GraphStore
from app.v2.storage.keyword_store import KeywordStore
from app.v2.storage.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class HybridRetrievalResult:
    analysis: QueryAnalysis
    expanded: ExpandedQuery
    selected_evidence: list[RerankedCandidate] = field(default_factory=list)
    sufficiency: SufficiencyDecision = field(
        default_factory=lambda: SufficiencyDecision(sufficient=False, confidence=0.0, coverage=0.0)
    )
    channel_counts: dict[str, int] = field(default_factory=dict)
    fused_count: int = 0
    dedup_count: int = 0


async def _retrieve_vector(
    queries: list[str],
    *,
    vector_store: VectorStore,
    user_id: Optional[str],
    n_results: int,
) -> list[list[RetrievedCandidate]]:
    async def _one(q: str) -> list[RetrievedCandidate]:
        try:
            # Query unfiltered first or user-scoped if metadata filter supported;
            # filter softly afterwards so global wiki/docs remain accessible!
            hits = await vector_store.search(q, n_results=n_results)
        except Exception as exc:
            logger.warning("VectorStore search failed for %r: %s", q, exc)
            return []

        out: list[RetrievedCandidate] = []
        rank_counter = 0
        for hit in hits:
            meta = dict(hit.metadata or {})
            hit_user = str(meta.get("user_id", "")).strip()
            if user_id and hit_user and hit_user != user_id:
                continue
            rank_counter += 1
            out.append(
                RetrievedCandidate(
                    doc_id=hit.doc_id,
                    text=hit.text,
                    title=str(meta.get("source_title", meta.get("title", hit.doc_id))),
                    topic=str(meta.get("topic", "")),
                    source_url=str(meta.get("source_url", "")),
                    source_type=str(meta.get("source_type", "wiki")),
                    channel="vector",
                    rank=rank_counter,
                    raw_score=float(hit.score),
                    metadata=meta,
                    node_id=str(meta.get("node_id", "")),
                )
            )
        return out

    return list(await asyncio.gather(*[_one(q) for q in queries[:4]]))


async def _retrieve_bm25(
    queries: list[str],
    lexical_terms: list[str],
    *,
    keyword_store: Optional[KeywordStore],
    user_id: Optional[str],
    n_results: int,
) -> list[list[RetrievedCandidate]]:
    if keyword_store is None:
        return []

    bm25_queries = list(queries[:3])
    if lexical_terms:
        lex_q = " ".join(lexical_terms[:8])
        if lex_q.lower() not in {q.lower() for q in bm25_queries}:
            bm25_queries.append(lex_q)

    async def _one(q: str) -> list[RetrievedCandidate]:
        try:
            hits = await keyword_store.search(q, n_results=n_results)
        except Exception as exc:
            logger.warning("BM25 search failed for %r: %s", q, exc)
            return []

        out: list[RetrievedCandidate] = []
        rank_counter = 0
        for hit in hits:
            meta = dict(hit.metadata or {})
            hit_user = str(meta.get("user_id", "")).strip()
            if user_id and hit_user and hit_user != user_id:
                continue
            rank_counter += 1
            out.append(
                RetrievedCandidate(
                    doc_id=hit.doc_id,
                    text=hit.text,
                    title=hit.title or str(meta.get("source_title", hit.doc_id)),
                    topic=hit.topic or str(meta.get("topic", "")),
                    source_url=str(meta.get("source_url", "")),
                    source_type=str(meta.get("source_type", "bm25")),
                    channel="bm25",
                    rank=rank_counter,
                    raw_score=float(hit.score),
                    metadata=meta,
                    node_id=str(meta.get("node_id", "")),
                )
            )
        return out

    return list(await asyncio.gather(*[_one(q) for q in bm25_queries]))


async def run_hybrid_retrieval(
    query: str,
    history: Optional[list[dict]] = None,
    *,
    vector_store: VectorStore,
    graph_store: GraphStore,
    keyword_store: Optional[KeywordStore] = None,
    user_id: Optional[str] = None,
    channel_weights: Optional[dict[str, float]] = None,
    cfg: Optional[V2Config] = None,
) -> HybridRetrievalResult:
    """Execute stages 1-8 of the hybrid retrieval pipeline."""
    if cfg is None:
        cfg = get_v2_config()

    # Stage 1: Query Understanding
    analysis = await understand_query(query, history=history, cfg=cfg)
    if analysis.is_ambiguous:
        return HybridRetrievalResult(
            analysis=analysis,
            expanded=ExpandedQuery(original=query, sub_queries=[analysis.normalized_query]),
            sufficiency=SufficiencyDecision(
                sufficient=False,
                confidence=0.0,
                coverage=0.0,
                reason="Query is ambiguous and requires clarification.",
            ),
        )

    # Pure greetings / casual chit-chat don't need study-graph retrieval
    if analysis.intent == "chat" and not analysis.study_memory_focus:
        return HybridRetrievalResult(
            analysis=analysis,
            expanded=ExpandedQuery(original=query, sub_queries=[analysis.normalized_query]),
            selected_evidence=[],
            sufficiency=SufficiencyDecision(
                sufficient=True,
                confidence=0.95,
                coverage=1.0,
                reason="Conversational greeting/chit-chat handled directly.",
            ),
            channel_counts={"vector": 0, "graph": 0, "bm25": 0},
        )

    # Stage 2: Query Expansion / Decomposition
    expanded = await expand_query(analysis, cfg=cfg)

    # Stage 3: Parallel Vector + Graph + BM25 Retrieval
    vec_task = _retrieve_vector(
        expanded.sub_queries,
        vector_store=vector_store,
        user_id=user_id,
        n_results=8,
    )
    graph_task = retrieve_from_graph(
        expanded.sub_queries,
        expanded.graph_entities or analysis.key_entities,
        graph_store=graph_store,
        user_id=user_id,
        hops=2,
        limit=10,
    )
    bm25_task = _retrieve_bm25(
        expanded.sub_queries,
        expanded.lexical_terms,
        keyword_store=keyword_store,
        user_id=user_id,
        n_results=8,
    )

    vec_lists, graph_list, bm25_lists = await asyncio.gather(vec_task, graph_task, bm25_task)

    all_lists: list[list[RetrievedCandidate]] = [
        *[lst for lst in vec_lists if lst],
        *([graph_list] if graph_list else []),
        *[lst for lst in bm25_lists if lst],
    ]
    channel_counts = {
        "vector": sum(len(lst) for lst in vec_lists),
        "graph": len(graph_list),
        "bm25": sum(len(lst) for lst in bm25_lists),
    }

    # Stage 4: Weighted RRF
    fused = rrf_fuse(all_lists, k=60, channel_weights=channel_weights or DEFAULT_CHANNEL_WEIGHTS)

    # Stage 5: Deduplication
    deduped = deduplicate_candidates(fused)

    # Stage 6: Cross-Encoder Reranking
    reranked = await rerank_candidates(
        analysis.normalized_query,
        deduped,
        entities=analysis.key_entities or expanded.graph_entities,
        cfg=cfg,
    )

    # Stage 7: Evidence Selection
    selected = select_evidence(reranked)

    # Stage 8: Evidence Sufficiency Gate
    sufficiency = await assess_sufficiency(analysis, expanded, selected, cfg=cfg)

    return HybridRetrievalResult(
        analysis=analysis,
        expanded=expanded,
        selected_evidence=selected,
        sufficiency=sufficiency,
        channel_counts=channel_counts,
        fused_count=len(fused),
        dedup_count=len(deduped),
    )
