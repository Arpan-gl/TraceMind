"""
TraceMind v2 — Deep Research Orchestrator (AGENTS.md §13, ARCHITECTURE.md §3)

Wires all 14 agents into the full research pipeline. This is the single entry
point used by the API layer and the voice pipeline.

Pipeline (full research route):
  1. Intent Router  → determine route
  2. Clarification  → ask if topic is vague
  3. Research Planner → sub-questions + adapter list
  4. Fan-out Source Agents (asyncio.gather, per sub-question × adapter)
  5. Ranker          → top-k + rest
  6. Crawl top-k sources (full text)
  7. Compressor      → summaries for rest
  8. Processing Pipeline → ProcessedChunks (entities, relations)
  9. Graph Builder   → GraphStore + VectorStore
 10. Wiki Generator  → initial draft
 11. Reviewer/Writer loop (max cfg.research.max_revision_rounds rounds)
 12. Report Service  → final ResearchReport
 13. Return OrchestratorResult

Chat route (fast path — no research):
  → Chat Agent (GraphRAG retrieval)
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Optional

from app.v2.agents.chat_agent import ChatResult, answer_from_evidence, chat
from app.v2.agents.clarification_agent import ClarificationResult, maybe_clarify
from app.v2.agents.compressor import compress_sources
from app.v2.agents.graph_builder import GraphBuildResult, build_graph
from app.v2.agents.intent_router import IntentResult, classify_intent
from app.v2.agents.karl_search_agent import run_karl_research_loop
from app.v2.agents.processor import process_sources
from app.v2.agents.ranker import RankerResult, rank_sources
from app.v2.agents.report_service import ResearchReport, generate_report
from app.v2.agents.research_planner import ResearchPlan, plan_research
from app.v2.agents.reviewer_writer import review_wiki, revise_wiki
from app.v2.agents.wiki_generator import WikiDraft, generate_wiki
from app.v2.config_loader import V2Config, get_v2_config
from app.v2.indexing.representation_program import (
    RepresentationProgram,
    load_active_representation_program,
)
from app.v2.learning.oapl_scorer import (
    calibrate_rrf_weights,
    compute_groundedness_reward,
)
from app.v2.learning.trajectory_store import SQLiteTrajectoryStore, TrajectoryRecord
from app.v2.memory.study_memory import StudyMemoryIngestor
from app.v2.retrieval.hybrid_pipeline import run_hybrid_retrieval
from app.v2.sources.github_agent import GitHubAgent
from app.v2.sources.paper_agent import PaperAgent
from app.v2.sources.source_adapter import SourceResult
from app.v2.sources.web_agent import WebAgent
from app.v2.storage.graph_store import GraphStore
from app.v2.storage.keyword_store import KeywordStore
from app.v2.storage.vector_store import VectorStore

logger = logging.getLogger(__name__)

# Concurrency limit for source agent fan-out
_MAX_SEARCH_CONCURRENT = 6


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class OrchestratorResult:
    """Unified result returned by the Orchestrator for any query."""

    route: str                         # "chat" | "research" | "clarification"

    # Chat path
    chat_result: Optional[ChatResult] = None

    # Clarification path
    clarification_question: str = ""

    # Research path
    report: Optional[ResearchReport] = None
    wiki: Optional[WikiDraft] = None
    research_plan: Optional[ResearchPlan] = None

    # Telemetry
    sources_found: int = 0
    chunks_indexed: int = 0
    revision_rounds: int = 0
    error: str = ""
    trajectory_id: str = ""
    evidence_channels: dict[str, int] = None  # type: ignore[assignment]
    sufficiency_confidence: float = 0.0
    karl_steps: int = 0
    oapl_advantage: float = 0.0
    studied_topic: str = ""
    sources_used: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.evidence_channels is None:
            self.evidence_channels = {}
        if self.sources_used is None:
            self.sources_used = []


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _adapter_factory(
    adapters: list[str], cfg: V2Config
) -> dict[str, Any]:
    """Instantiate source adapters by name."""
    mapping = {}
    if "web" in adapters:
        mapping["web"] = WebAgent(cfg)
    if "github" in adapters:
        mapping["github"] = GitHubAgent(cfg)
    if "paper" in adapters:
        mapping["paper"] = PaperAgent(cfg)
    return mapping


async def _fan_out_search(
    sub_questions: list[str],
    adapters: dict,
    max_results: int,
) -> list[SourceResult]:
    """Search all sub-questions across all adapters concurrently."""
    semaphore = asyncio.Semaphore(_MAX_SEARCH_CONCURRENT)

    async def _one(question: str, adapter) -> list[SourceResult]:
        async with semaphore:
            return await adapter.search(question, max_results=max_results)

    tasks = [
        _one(q, adapter)
        for q in sub_questions
        for adapter in adapters.values()
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    all_sources: list[SourceResult] = []
    for r in results:
        if isinstance(r, list):
            all_sources.extend(r)
    return all_sources


async def _crawl_top_k(
    top_k: list,
    cfg: V2Config,
) -> list[SourceResult]:
    """Fetch full text for top-k sources concurrently."""
    from app.v2.sources.crawl import fetch_text

    async def _crawl_one(scored) -> SourceResult:
        source = scored.source
        if source.full_text:
            return source
        try:
            full_text = await asyncio.wait_for(
                fetch_text(source.url, timeout=cfg.crawl.timeout_seconds),
                timeout=cfg.crawl.timeout_seconds + 2,
            )
            source.full_text = full_text
        except Exception as exc:
            logger.warning("Crawl failed for %s: %s", source.url, exc)
        return source

    crawled = await asyncio.gather(*[_crawl_one(s) for s in top_k], return_exceptions=True)
    return [r for r in crawled if isinstance(r, SourceResult)]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def run_hybrid_orchestrator(
    query: str,
    history: Optional[list[dict]] = None,
    *,
    graph_store: GraphStore,
    vector_store: VectorStore,
    keyword_store: Optional[KeywordStore] = None,
    trajectory_store: Optional[SQLiteTrajectoryStore] = None,
    user_id: str = "",
    conversation_id: str = "",
    cfg: Optional[V2Config] = None,
) -> OrchestratorResult:
    """
    Full 11-stage Hybrid Retrieval + KARL + AutoIndex + OAPL + Study Memory
    orchestration pipeline matching Diagram 1.
    """
    if cfg is None:
        cfg = get_v2_config()
    if history is None:
        history = []

    # Calibrate RRF channel weights from logged OAPL trajectories when available
    channel_weights = {
        "vector": cfg.hybrid.vector_weight,
        "graph": cfg.hybrid.graph_weight,
        "bm25": cfg.hybrid.bm25_weight,
    }
    if trajectory_store is not None:
        try:
            recent_trajs = await trajectory_store.list_trajectories(limit=100)
            if recent_trajs:
                channel_weights = calibrate_rrf_weights(recent_trajs, base_weights=channel_weights)
        except Exception as exc:
            logger.warning("OAPL calibration skipped: %s", exc)

    # Stages 1-8: Query Understanding -> Expansion -> 3-Way Retrieval -> RRF ->
    # Dedup -> Cross-Encoder Rerank -> Evidence Selection -> Sufficiency Gate
    hybrid = await run_hybrid_retrieval(
        query,
        history=history,
        vector_store=vector_store,
        graph_store=graph_store,
        keyword_store=keyword_store,
        user_id=user_id or None,
        channel_weights=channel_weights,
        cfg=cfg,
    )

    if hybrid.analysis.is_ambiguous:
        question = hybrid.analysis.clarification_question or f"Could you clarify what aspect of '{query}' you want to explore?"
        return OrchestratorResult(
            route="clarification",
            clarification_question=question,
            evidence_channels=hybrid.channel_counts,
        )

    evidence_ids = [e.candidate.doc_id for e in hybrid.selected_evidence]
    channels_used = sorted({ch for e in hybrid.selected_evidence for ch in e.candidate.channels})

    # Stage 9a: Evidence sufficient? YES -> Build Evidence Context -> Chat Agent
    if hybrid.sufficiency.sufficient:
        chat_res, oapl_res = await answer_from_evidence(
            query,
            hybrid.selected_evidence,
            history=history,
            intent=hybrid.analysis.intent,
            cfg=cfg,
        )
        if hybrid.analysis.intent == "chat" and not hybrid.analysis.study_memory_focus:
            from app.v2.memory.study_memory import StudyIngestionResult
            study_res = StudyIngestionResult(skipped=True)
        else:
            study_res = await StudyMemoryIngestor.ingest_study_turn(
                user_query=query,
                assistant_answer=chat_res.answer,
                graph_store=graph_store,
                vector_store=vector_store,
                keyword_store=keyword_store,
                user_id=user_id,
                conversation_id=conversation_id,
                topic_hint=" ".join(hybrid.analysis.key_entities[:3]),
                cfg=cfg,
            )
        traj_id = ""
        if trajectory_store is not None:
            try:
                rec = await trajectory_store.log_trajectory(
                    TrajectoryRecord(
                        user_id=user_id,
                        conversation_id=conversation_id,
                        query=query,
                        route="chat",
                        channels=channels_used,
                        evidence_ids=evidence_ids,
                        selected_answer=chat_res.answer,
                        groundedness_reward=oapl_res.reward,
                        advantage=oapl_res.advantage,
                    )
                )
                traj_id = rec.trajectory_id
            except Exception as exc:
                logger.warning("Trajectory logging failed: %s", exc)

        return OrchestratorResult(
            route="chat",
            chat_result=chat_res,
            chunks_indexed=study_res.chunks_indexed,
            trajectory_id=traj_id,
            evidence_channels=hybrid.channel_counts,
            sufficiency_confidence=hybrid.sufficiency.confidence,
            oapl_advantage=oapl_res.advantage,
            studied_topic=study_res.topic,
            sources_used=chat_res.sources_used,
        )

    # Stage 9b: Evidence sufficient? NO -> KARL Research Loop + Research Planner
    topic = hybrid.analysis.normalized_query or query
    try:
        plan = await plan_research(topic, cfg=cfg)
    except Exception as exc:
        logger.error("Research Planner failed: %s", exc)
        from app.v2.agents.research_planner import ResearchPlan
        plan = ResearchPlan(
            topic=topic,
            sub_questions=hybrid.expanded.sub_queries or [f"What is {topic}?"],
            source_adapters=["web"],
            round_count=1,
        )

    if plan.low_confidence and not hybrid.analysis.key_entities:
        return OrchestratorResult(
            route="clarification",
            clarification_question=f"Could you give more detail about what aspect of '{topic}' you want to research?",
            evidence_channels=hybrid.channel_counts,
        )

    adapters = _adapter_factory(plan.source_adapters, cfg)
    karl_res = await run_karl_research_loop(
        topic,
        initial_queries=plan.sub_questions,
        missing_aspects=hybrid.sufficiency.missing_aspects,
        search_fn=lambda qs: _fan_out_search(qs, adapters, max_results=cfg.search.max_results),
        max_steps=cfg.karl.max_steps,
        compression_char_threshold=cfg.karl.compression_char_threshold,
        cfg=cfg,
    )
    all_sources = karl_res.sources

    try:
        ranked: RankerResult = await rank_sources(
            topic,
            all_sources,
            top_k=cfg.research.top_k_full_scrape,
            cfg=cfg,
        )
    except Exception as exc:
        logger.error("Ranker failed: %s", exc)
        from app.v2.agents.ranker import RankerResult, ScoredResult
        scored = [ScoredResult(s, 0.7, 0.5, 0.7, 0.7) for s in all_sources[:cfg.research.top_k_full_scrape]]
        ranked = RankerResult(top_k=scored, rest=[], all_ranked=scored)

    top_k_sources = await _crawl_top_k(ranked.top_k, cfg)
    try:
        compressed = await compress_sources(ranked.rest, cfg=cfg)
    except Exception as exc:
        logger.error("Compressor failed: %s", exc)
        compressed = []

    try:
        chunks = await process_sources(top_k_sources, compressed, topic=topic, cfg=cfg)
    except Exception as exc:
        logger.error("Processor failed: %s", exc)
        chunks = []

    rep_cfg = await load_active_representation_program(cfg.storage.sqlite_path)
    program = RepresentationProgram(rep_cfg)
    try:
        graph_result: GraphBuildResult = await build_graph(
            chunks,
            graph_store=graph_store,
            vector_store=vector_store,
            keyword_store=keyword_store,
            representation_program=program,
            user_id=user_id,
            cfg=cfg,
        )
        chunks_indexed = graph_result.chunks_indexed
    except Exception as exc:
        logger.error("Graph Builder failed: %s", exc)
        chunks_indexed = 0

    try:
        wiki = await generate_wiki(topic, chunks, cfg=cfg)
    except Exception as exc:
        logger.error("Wiki Generator failed: %s", exc)
        wiki = WikiDraft(topic=topic, title=f"Research: {topic}", summary="(generation failed)", sections=[])

    revision_rounds = 0
    for _ in range(cfg.research.max_revision_rounds):
        try:
            review = await review_wiki(wiki, topic, cfg=cfg)
            if review.approved:
                break
            wiki = await revise_wiki(wiki, review, cfg=cfg)
            revision_rounds += 1
        except Exception as exc:
            logger.error("Reviewer/Writer loop failed: %s", exc)
            break

    try:
        report = await generate_report(topic, wiki, plan, all_sources, cfg=cfg)
    except Exception as exc:
        logger.error("Report Service failed: %s", exc)
        from app.v2.agents.report_service import ResearchReport
        report = ResearchReport(
            topic=topic,
            title=wiki.title,
            executive_summary=wiki.summary,
            key_findings=[],
            sections=[],
            references=[],
        )

    study_res = await StudyMemoryIngestor.ingest_study_turn(
        user_query=query,
        assistant_answer=report.executive_summary or report.markdown[:1200],
        graph_store=graph_store,
        vector_store=vector_store,
        keyword_store=keyword_store,
        user_id=user_id,
        conversation_id=conversation_id,
        topic_hint=topic,
        cfg=cfg,
    )

    reward = compute_groundedness_reward(report.executive_summary, hybrid.selected_evidence)
    traj_id = ""
    if trajectory_store is not None:
        try:
            rec = await trajectory_store.log_trajectory(
                TrajectoryRecord(
                    user_id=user_id,
                    conversation_id=conversation_id,
                    query=query,
                    route="research",
                    channels=channels_used or ["web"],
                    evidence_ids=evidence_ids,
                    selected_answer=report.executive_summary,
                    groundedness_reward=reward,
                    advantage=0.0,
                    metadata={"karl_steps": karl_res.steps_executed, "sources_found": len(all_sources)},
                )
            )
            traj_id = rec.trajectory_id
        except Exception as exc:
            logger.warning("Research trajectory logging failed: %s", exc)

    return OrchestratorResult(
        route="research",
        report=report,
        wiki=wiki,
        research_plan=plan,
        sources_found=len(all_sources),
        chunks_indexed=chunks_indexed + study_res.chunks_indexed,
        revision_rounds=revision_rounds,
        trajectory_id=traj_id,
        evidence_channels=hybrid.channel_counts,
        sufficiency_confidence=hybrid.sufficiency.confidence,
        karl_steps=karl_res.steps_executed,
        studied_topic=study_res.topic or topic,
        sources_used=[r.title or r.url for r in report.references[:6]],
    )


async def run_research(
    query: str,
    history: Optional[list[dict]] = None,
    *,
    graph_store: GraphStore,
    vector_store: VectorStore,
    keyword_store: Optional[KeywordStore] = None,
    trajectory_store: Optional[SQLiteTrajectoryStore] = None,
    user_id: str = "",
    conversation_id: str = "",
    cfg: Optional[V2Config] = None,
) -> OrchestratorResult:
    """
    Main entry point for all user queries.
    When `keyword_store` is supplied (standard v2 runtime), runs the full
    11-stage Hybrid + KARL + AutoIndex + OAPL + StudyMemory pipeline.
    """
    if keyword_store is not None:
        return await run_hybrid_orchestrator(
            query,
            history=history,
            graph_store=graph_store,
            vector_store=vector_store,
            keyword_store=keyword_store,
            trajectory_store=trajectory_store,
            user_id=user_id,
            conversation_id=conversation_id,
            cfg=cfg,
        )
    """
    Main entry point for all user queries.

    Args:
        query:        The user's question or research topic.
        history:      Previous conversation turns (list of {role, content} dicts).
        graph_store:  Injected GraphStore implementation.
        vector_store: Injected VectorStore implementation.
        cfg:          V2Config (uses get_v2_config() if not provided).

    Returns:
        OrchestratorResult with route-specific payload.
    """
    if cfg is None:
        cfg = get_v2_config()
    if history is None:
        history = []

    logger.info("Orchestrator: query=%r", query[:80])

    # ------------------------------------------------------------------
    # Step 1: Intent routing
    # ------------------------------------------------------------------
    try:
        intent = await classify_intent(query, cfg=cfg)
    except Exception as exc:
        logger.error("Intent routing failed: %s", exc)
        intent = IntentResult(route="research", confidence=0.5)

    # ------------------------------------------------------------------
    # Step 2: Chat fast-path
    # ------------------------------------------------------------------
    if intent.route == "chat":
        try:
            chat_res = await chat(
                query,
                history=history,
                graph_store=graph_store,
                vector_store=vector_store,
                cfg=cfg,
            )
        except Exception as exc:
            logger.error("Chat Agent failed: %s", exc)
            from app.v2.agents.chat_agent import ChatResult
            chat_res = ChatResult(
                answer="I encountered an error. Please try again.",
                grounded=False,
                needs_research=True,
                sources_used=[],
            )
        if not chat_res.needs_research:
            return OrchestratorResult(route="chat", chat_result=chat_res)
        # Fall through to research if chat says it needs more info

    # ------------------------------------------------------------------
    # Step 3: Clarification
    # ------------------------------------------------------------------
    try:
        clarification = await maybe_clarify(query, cfg=cfg)
    except Exception as exc:
        logger.error("Clarification failed: %s", exc)
        clarification = ClarificationResult(
            needs_clarification=False, question="", pass_through_topic=query
        )

    if clarification.needs_clarification:
        return OrchestratorResult(
            route="clarification",
            clarification_question=clarification.question,
        )

    topic = clarification.pass_through_topic or query

    # ------------------------------------------------------------------
    # Step 4: Research Planning
    # ------------------------------------------------------------------
    try:
        plan = await plan_research(topic, cfg=cfg)
    except Exception as exc:
        logger.error("Research Planner failed: %s", exc)
        from app.v2.agents.research_planner import ResearchPlan
        plan = ResearchPlan(
            topic=topic,
            sub_questions=[f"What is {topic}?", f"Key aspects of {topic}?"],
            source_adapters=["web"],
            round_count=1,
        )

    if plan.low_confidence:
        # Planner thinks the topic is still too vague — ask for clarification
        return OrchestratorResult(
            route="clarification",
            clarification_question=f"Could you give more detail about what aspect of '{topic}' you want to research?",
        )

    # ------------------------------------------------------------------
    # Step 5: Fan-out source search
    # ------------------------------------------------------------------
    adapters = _adapter_factory(plan.source_adapters, cfg)
    all_sources = await _fan_out_search(
        plan.sub_questions, adapters, max_results=cfg.search.max_results
    )
    logger.info("Orchestrator: found %d raw sources", len(all_sources))

    # ------------------------------------------------------------------
    # Step 6: Rank sources
    # ------------------------------------------------------------------
    try:
        ranked: RankerResult = await rank_sources(
            topic,
            all_sources,
            top_k=cfg.research.top_k_full_scrape,
            cfg=cfg,
        )
    except Exception as exc:
        logger.error("Ranker failed: %s", exc)
        from app.v2.agents.ranker import RankerResult, ScoredResult
        scored = [
            ScoredResult(s, 0.7, 0.5, 0.7, 0.7) for s in all_sources[:cfg.research.top_k_full_scrape]
        ]
        ranked = RankerResult(top_k=scored, rest=[], all_ranked=scored)

    # ------------------------------------------------------------------
    # Step 7: Crawl top-k for full text
    # ------------------------------------------------------------------
    top_k_sources = await _crawl_top_k(ranked.top_k, cfg)

    # ------------------------------------------------------------------
    # Step 8: Compress rest
    # ------------------------------------------------------------------
    try:
        compressed = await compress_sources(ranked.rest, cfg=cfg)
    except Exception as exc:
        logger.error("Compressor failed: %s", exc)
        compressed = []

    # ------------------------------------------------------------------
    # Step 9: Processing Pipeline
    # ------------------------------------------------------------------
    try:
        chunks = await process_sources(top_k_sources, compressed, topic=topic, cfg=cfg)
    except Exception as exc:
        logger.error("Processor failed: %s", exc)
        chunks = []

    # ------------------------------------------------------------------
    # Step 10: Graph Builder
    # ------------------------------------------------------------------
    try:
        graph_result: GraphBuildResult = await build_graph(
            chunks,
            graph_store=graph_store,
            vector_store=vector_store,
            cfg=cfg,
        )
        chunks_indexed = graph_result.chunks_indexed
    except Exception as exc:
        logger.error("Graph Builder failed: %s", exc)
        chunks_indexed = 0

    # ------------------------------------------------------------------
    # Step 11: Wiki Generation
    # ------------------------------------------------------------------
    try:
        wiki = await generate_wiki(topic, chunks, cfg=cfg)
    except Exception as exc:
        logger.error("Wiki Generator failed: %s", exc)
        wiki = WikiDraft(
            topic=topic, title=f"Research: {topic}",
            summary="(generation failed)", sections=[]
        )

    # ------------------------------------------------------------------
    # Step 12: Reviewer/Writer loop
    # ------------------------------------------------------------------
    revision_rounds = 0
    for _ in range(cfg.research.max_revision_rounds):
        try:
            review = await review_wiki(wiki, topic, cfg=cfg)
            if review.approved:
                break
            wiki = await revise_wiki(wiki, review, cfg=cfg)
            revision_rounds += 1
        except Exception as exc:
            logger.error("Reviewer/Writer loop failed: %s", exc)
            break

    # ------------------------------------------------------------------
    # Step 13: Report Service
    # ------------------------------------------------------------------
    try:
        report = await generate_report(topic, wiki, plan, all_sources, cfg=cfg)
    except Exception as exc:
        logger.error("Report Service failed: %s", exc)
        from app.v2.agents.report_service import ResearchReport
        report = ResearchReport(
            topic=topic, title=wiki.title,
            executive_summary=wiki.summary,
            key_findings=[], sections=[], references=[]
        )

    logger.info(
        "Orchestrator: done. route=research, sources=%d, chunks=%d, revisions=%d",
        len(all_sources), chunks_indexed, revision_rounds,
    )
    return OrchestratorResult(
        route="research",
        report=report,
        wiki=wiki,
        research_plan=plan,
        sources_found=len(all_sources),
        chunks_indexed=chunks_indexed,
        revision_rounds=revision_rounds,
    )
