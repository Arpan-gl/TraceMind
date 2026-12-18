"""Unit & integration tests for Phase 3: KARL loop, OAPL scoring, and Cross-Chat Study Memory."""

from __future__ import annotations

import textwrap
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
import yaml

from app.v2.agents.karl_search_agent import run_karl_research_loop
from app.v2.agents.ranker import RankerResult, ScoredResult
from app.v2.agents.report_service import ResearchReport
from app.v2.agents.research_planner import ResearchPlan
from app.v2.agents.reviewer_writer import ReviewResult
from app.v2.agents.wiki_generator import WikiDraft, WikiSection
from app.v2.config_loader import _build_v2_config, get_v2_config
from app.v2.learning.oapl_scorer import (
    CandidateTrajectory,
    calibrate_rrf_weights,
    select_best_oapl_candidate,
)
from app.v2.learning.trajectory_store import SQLiteTrajectoryStore, TrajectoryRecord
from app.v2.memory.study_memory import StudyMemoryIngestor
from app.v2.orchestrator import run_hybrid_orchestrator
from app.v2.retrieval.rerank_and_gate import RerankedCandidate
from app.v2.retrieval.rrf_fusion import FusedCandidate
from app.v2.sources.source_adapter import SourceResult
from app.v2.storage.bm25_store import SQLiteBM25Store
from app.v2.storage.sqlite_graph_store import SQLiteGraphStore
from app.v2.storage.vector_store import VectorDocument, VectorSearchResult, VectorStore

MINIMAL_YAML = textwrap.dedent("""\
    llm:
      default_model: "test/default"
      cheap_model: "test/cheap"
      base_url: "https://openrouter.ai/api/v1"
      timeout_seconds: 30
      max_tokens: 2048
    stt:
      provider: groq
      model: whisper-large-v3
      timeout_seconds: 20
    search:
      primary: duckduckgo
      fallback: duckduckgo
      max_results: 5
      timeout_seconds: 5
    crawl:
      timeout_seconds: 5
      max_bytes: 500000
    research:
      query_rounds: 2
      subquestions_per_round: 4
      top_k_full_scrape: 3
      max_revision_rounds: 1
    storage:
      sqlite_path: data/test.db
      chroma_path: data/test_chroma
      raw_docs_path: data/test_raw
      chroma_collection: test_col
    logging:
      log_file: data/logs/test.jsonl
      level: DEBUG
""")


class InMemoryVectorStore(VectorStore):
    def __init__(self):
        self.docs: dict[str, VectorDocument] = {}

    async def initialize(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def upsert(self, documents: list[VectorDocument]) -> None:
        for d in documents:
            self.docs[d.doc_id] = d

    async def delete(self, doc_ids: list[str]) -> None:
        for did in doc_ids:
            self.docs.pop(did, None)

    async def count(self) -> int:
        return len(self.docs)

    async def search(self, query: str, *, n_results: int = 10, filter_metadata=None) -> list[VectorSearchResult]:
        q_terms = {t.lower() for t in query.split() if len(t) > 2}
        scored: list[VectorSearchResult] = []
        for d in self.docs.values():
            text_l = d.text.lower()
            hits = sum(1 for t in q_terms if t in text_l)
            score = min(0.95, 0.35 + 0.15 * hits) if hits else 0.1
            scored.append(VectorSearchResult(doc_id=d.doc_id, text=d.text, metadata=d.metadata, score=score))
        scored.sort(key=lambda r: -r.score)
        return scored[:n_results]


@pytest.fixture(autouse=True)
def _clear_cfg():
    get_v2_config.cache_clear()
    yield
    get_v2_config.cache_clear()


@pytest.fixture()
def cfg(tmp_path):
    c = _build_v2_config(yaml.safe_load(MINIMAL_YAML))
    c.storage.sqlite_path = str(tmp_path / "study.db")
    return c


@pytest_asyncio.fixture()
async def real_stores(tmp_path):
    gs = SQLiteGraphStore(str(tmp_path / "study.db"))
    bs = SQLiteBM25Store(str(tmp_path / "bm25.db"))
    ts = SQLiteTrajectoryStore(str(tmp_path / "traj.db"))
    vs = InMemoryVectorStore()
    await gs.initialize()
    await bs.initialize()
    await ts.initialize()
    await vs.initialize()
    yield gs, vs, bs, ts
    await gs.close()
    await bs.close()
    await ts.close()


@pytest.mark.asyncio
async def test_karl_loop_compresses_long_trajectory(cfg):
    step_calls = 0

    async def fake_search(queries):
        nonlocal step_calls
        step_calls += 1
        return [
            SourceResult(
                url=f"https://example.com/{step_calls}",
                title=f"Source {step_calls}",
                snippet="Long evidence " * 30,
                full_text="Detailed architecture evidence " * 80,
                source_type="paper",
            )
        ]

    res = await run_karl_research_loop(
        "KARL trajectory compression",
        initial_queries=["KARL paper"],
        missing_aspects=["compression threshold"],
        search_fn=fake_search,
        max_steps=2,
        compression_char_threshold=500,
        cfg=cfg,
    )
    assert res.steps_executed >= 1
    assert res.compression_triggered is True
    assert len(res.compressed_notes) > 0
    assert len(res.sources) >= 1


@pytest.mark.asyncio
async def test_oapl_candidate_selection_and_calibration(real_stores):
    _, _, _, ts = real_stores
    evidence = [
        RerankedCandidate(
            candidate=FusedCandidate(
                doc_id="ev1",
                text="OAPL handles 400 gradient steps of policy lag using beta1 and beta2 KL penalties.",
                title="OAPL Paper",
                topic="OAPL",
                source_url="paper://oapl",
                source_type="paper",
                rrf_score=0.04,
                best_raw_score=0.9,
                channels=["vector", "graph", "bm25"],
            ),
            cross_score=0.92,
            final_score=0.90,
        )
    ]

    weak = CandidateTrajectory(answer="I do not know.", prior_confidence=0.9)
    strong = CandidateTrajectory(
        answer="OAPL handles 400 gradient steps of policy lag using beta1 and beta2 KL penalties. Sources: OAPL Paper",
        cited_titles=["OAPL Paper"],
        prior_confidence=0.9,
    )

    sel = select_best_oapl_candidate([weak, strong], evidence, beta1=0.5, beta2=0.1)
    assert sel.selected.answer == strong.answer
    assert sel.advantage > 0.0

    rec = TrajectoryRecord(
        user_id="u1",
        conversation_id="c1",
        query="What is OAPL?",
        route="chat",
        channels=["graph", "bm25"],
        evidence_ids=["ev1"],
        selected_answer=strong.answer,
        groundedness_reward=sel.reward,
        advantage=sel.advantage,
    )
    await ts.log_trajectory(rec)
    updated = await ts.record_feedback(rec.trajectory_id, 1)
    assert updated is True

    trajs = await ts.list_trajectories()
    new_weights = calibrate_rrf_weights(trajs)
    assert new_weights["graph"] > 1.05
    assert new_weights["bm25"] > 1.0


@pytest.mark.asyncio
async def test_cross_chat_study_memory_persists_from_tab1_to_new_chat(cfg, real_stores):
    gs, vs, bs, ts = real_stores

    # Tab 1: user studies AutoIndex representation programs
    ingest_res = await StudyMemoryIngestor.ingest_study_turn(
        user_query="Explain AutoIndex representation programs",
        assistant_answer=(
            "AutoIndex optimizes document representation before indexing using an Analysis Agent "
            "and Code Agent to improve BM25 Recall@100 and nDCG@10 without extra query-time LLM cost."
        ),
        graph_store=gs,
        vector_store=vs,
        keyword_store=bs,
        user_id="student_1",
        conversation_id="tab_1",
        cfg=cfg,
    )
    assert ingest_res.skipped is False
    assert ingest_res.nodes_added >= 1
    assert ingest_res.chunks_indexed >= 1

    # Tab 2: brand-new conversation (empty history!) asks about what was studied
    with patch(
        "app.v2.agents.chat_agent.chat_completion",
        new=AsyncMock(return_value="From your earlier study on AutoIndex, it uses an Analysis Agent and Code Agent to improve BM25 Recall@100."),
    ):
        result = await run_hybrid_orchestrator(
            "What did I study about AutoIndex?",
            history=[],
            graph_store=gs,
            vector_store=vs,
            keyword_store=bs,
            trajectory_store=ts,
            user_id="student_1",
            conversation_id="tab_2",
            cfg=cfg,
        )

    assert result.route == "chat"
    assert result.chat_result is not None
    assert "AutoIndex" in result.chat_result.answer
    assert result.evidence_channels["bm25"] >= 1
    assert result.evidence_channels["graph"] >= 1
    assert result.trajectory_id != ""


@pytest.mark.asyncio
async def test_hybrid_orchestrator_triggers_karl_when_evidence_insufficient(cfg, real_stores):
    gs, vs, bs, ts = real_stores

    mock_plan = ResearchPlan(topic="Quantum Error Correction", sub_questions=["surface codes"], source_adapters=["web"], round_count=1)
    mock_src = SourceResult(url="https://ex.com/qec", title="QEC Guide", snippet="Surface codes correct bit and phase flips.", source_type="web", full_text="Surface codes correct bit and phase flip errors in quantum computers.")
    mock_ranked = RankerResult(top_k=[ScoredResult(mock_src, 0.9, 0.8, 0.7, 0.84)], rest=[], all_ranked=[])
    mock_wiki = WikiDraft(topic="Quantum Error Correction", title="QEC", summary="Surface codes protect qubits.", sections=[WikiSection("Overview", "Details", ["https://ex.com/qec"])])
    mock_report = ResearchReport(topic="Quantum Error Correction", title="QEC Report", executive_summary="Surface codes protect logical qubits.", key_findings=["Threshold theorem"], sections=[], references=[], markdown="# QEC Report")

    with patch("app.v2.orchestrator.plan_research", new=AsyncMock(return_value=mock_plan)):
        with patch("app.v2.orchestrator._fan_out_search", new=AsyncMock(return_value=[mock_src])):
            with patch("app.v2.orchestrator.rank_sources", new=AsyncMock(return_value=mock_ranked)):
                with patch("app.v2.orchestrator._crawl_top_k", new=AsyncMock(return_value=[mock_src])):
                    with patch("app.v2.orchestrator.compress_sources", new=AsyncMock(return_value=[])):
                        with patch("app.v2.orchestrator.process_sources", new=AsyncMock(return_value=[])):
                            with patch("app.v2.orchestrator.build_graph", new=AsyncMock(return_value=MagicMock(chunks_indexed=2))):
                                with patch("app.v2.orchestrator.generate_wiki", new=AsyncMock(return_value=mock_wiki)):
                                    with patch("app.v2.orchestrator.review_wiki", new=AsyncMock(return_value=ReviewResult(approved=True, score=0.95))):
                                        with patch("app.v2.orchestrator.generate_report", new=AsyncMock(return_value=mock_report)):
                                            res = await run_hybrid_orchestrator(
                                                "Explain surface codes in quantum error correction",
                                                graph_store=gs,
                                                vector_store=vs,
                                                keyword_store=bs,
                                                trajectory_store=ts,
                                                user_id="student_1",
                                                conversation_id="tab_3",
                                                cfg=cfg,
                                            )

    assert res.route == "research"
    assert res.karl_steps >= 1
    assert res.report is not None
    assert res.report.title == "QEC Report"
    assert res.trajectory_id != ""


@pytest.mark.asyncio
async def test_greeting_skips_unrelated_study_graph_context(cfg, real_stores):
    gs, vs, bs, ts = real_stores
    await StudyMemoryIngestor.ingest_study_turn(
        user_query="Explain OAPL",
        assistant_answer="OAPL is an off-policy RL algorithm handling 400 steps of lag.",
        graph_store=gs,
        vector_store=vs,
        keyword_store=bs,
        user_id="student_1",
        conversation_id="tab_1",
        cfg=cfg,
    )

    with patch(
        "app.v2.agents.chat_agent.chat_completion",
        new=AsyncMock(return_value="Hi! How can I help you study today?"),
    ):
        res = await run_hybrid_orchestrator(
            "hi",
            history=[],
            graph_store=gs,
            vector_store=vs,
            keyword_store=bs,
            trajectory_store=ts,
            user_id="student_1",
            conversation_id="tab_2",
            cfg=cfg,
        )

    assert res.route == "chat"
    assert res.chat_result is not None
    assert "Hi!" in res.chat_result.answer
    assert res.evidence_channels == {"vector": 0, "graph": 0, "bm25": 0}
    assert res.studied_topic == ""
