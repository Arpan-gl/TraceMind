"""Unit & integration tests for Phase 2: 11-stage hybrid retrieval pipeline."""

from __future__ import annotations

import textwrap
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
import yaml

from app.v2.config_loader import _build_v2_config, get_v2_config
from app.v2.retrieval.hybrid_pipeline import run_hybrid_retrieval
from app.v2.retrieval.query_expander import expand_query
from app.v2.retrieval.query_understanding import understand_query
from app.v2.retrieval.rerank_and_gate import (
    assess_sufficiency,
    deduplicate_candidates,
    rerank_candidates,
    select_evidence,
)
from app.v2.retrieval.rrf_fusion import FusedCandidate, RetrievedCandidate, rrf_fuse
from app.v2.storage.bm25_store import SQLiteBM25Store
from app.v2.storage.graph_store import Edge, Node
from app.v2.storage.keyword_store import KeywordDocument
from app.v2.storage.sqlite_graph_store import SQLiteGraphStore
from app.v2.storage.vector_store import VectorSearchResult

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


@pytest.fixture(autouse=True)
def _clear_cfg():
    get_v2_config.cache_clear()
    yield
    get_v2_config.cache_clear()


@pytest.fixture()
def cfg():
    return _build_v2_config(yaml.safe_load(MINIMAL_YAML))


@pytest_asyncio.fixture()
async def stores(tmp_path):
    gs = SQLiteGraphStore(str(tmp_path / "graph.db"))
    bs = SQLiteBM25Store(str(tmp_path / "bm25.db"))
    await gs.initialize()
    await bs.initialize()
    yield gs, bs
    await gs.close()
    await bs.close()


@pytest.mark.asyncio
async def test_query_understanding_and_expansion(cfg):
    analysis = await understand_query("What did I study about OAPL and KARL?", cfg=cfg)
    assert analysis.intent == "study_recall"
    assert analysis.study_memory_focus is True
    assert "OAPL" in analysis.key_entities

    expanded = await expand_query(analysis, cfg=cfg)
    assert len(expanded.sub_queries) >= 1
    assert "OAPL" in expanded.graph_entities


def test_rrf_fusion_boosts_multi_channel_hits():
    vec_list = [
        RetrievedCandidate("d_shared", "OAPL uses lagged policy updates.", "OAPL", "RL", "u1", "paper", "vector", 1, 0.9),
        RetrievedCandidate("d_vec_only", "PPO clips ratios.", "PPO", "RL", "u2", "paper", "vector", 2, 0.8),
    ]
    bm25_list = [
        RetrievedCandidate("d_bm25_only", "GRPO baseline.", "GRPO", "RL", "u3", "paper", "bm25", 1, 0.85),
        RetrievedCandidate("d_shared", "OAPL uses lagged policy updates.", "OAPL", "RL", "u1", "paper", "bm25", 2, 0.82),
    ]
    fused = rrf_fuse([vec_list, bm25_list], k=60)
    assert fused[0].doc_id == "d_shared"
    assert set(fused[0].channels) == {"vector", "bm25"}


def test_deduplication_merges_near_duplicates():
    c1 = FusedCandidate("a", "OAPL handles 400 gradient steps of lag cleanly.", "OAPL", "RL", "u1", "paper", 0.03, 0.9, ["vector"])
    c2 = FusedCandidate("b", "[Topic: RL] OAPL handles 400 gradient steps of lag cleanly!", "OAPL", "RL", "u1", "paper", 0.02, 0.8, ["bm25"])
    deduped = deduplicate_candidates([c1, c2])
    assert len(deduped) == 1
    assert set(deduped[0].channels) == {"vector", "bm25"}


@pytest.mark.asyncio
async def test_rerank_select_and_sufficiency_gate(cfg):
    c1 = FusedCandidate("d1", "OAPL uses advantage-based off-policy RL with beta1 and beta2 KL penalties.", "OAPL", "RL", "src1", "study_chat", 0.04, 0.92, ["vector", "bm25"])
    c2 = FusedCandidate("d2", "Cooking pasta takes 10 minutes in salted water.", "Cooking", "Food", "src2", "web", 0.01, 0.2, ["bm25"])

    analysis = await understand_query("What did I study about OAPL?", cfg=cfg)
    expanded = await expand_query(analysis, cfg=cfg)
    reranked = await rerank_candidates(analysis.normalized_query, [c2, c1], entities=["OAPL"], cfg=cfg)
    assert reranked[0].candidate.doc_id == "d1"

    selected = select_evidence(reranked, max_items=5, max_chars=2000)
    assert selected[0].candidate.doc_id == "d1"

    suff = await assess_sufficiency(analysis, expanded, selected, cfg=cfg)
    assert suff.sufficient is True

    empty_suff = await assess_sufficiency(analysis, expanded, [], cfg=cfg)
    assert empty_suff.sufficient is False
    assert len(empty_suff.missing_aspects) >= 1


@pytest.mark.asyncio
async def test_full_hybrid_pipeline_retrieves_across_vector_graph_bm25(cfg, stores):
    gs, bs = stores
    await gs.upsert_node(Node(
        node_id="ent_karl",
        node_type="Paper",
        label="KARL",
        properties={"topic": "Agentic Search", "summary": "KARL uses iterative vector search and context compression.", "user_id": "user_1"},
    ))
    await gs.upsert_node(Node(
        node_id="ent_oapl",
        node_type="Concept",
        label="OAPL",
        properties={"topic": "Agentic Search", "summary": "Off-policy RL algorithm powering KARL.", "user_id": "user_1"},
    ))
    await gs.upsert_edge(Edge(
        edge_id="e1",
        source_id="ent_karl",
        target_id="ent_oapl",
        relation="USED_IN",
        confidence=0.95,
    ))
    await bs.upsert([
        KeywordDocument(
            doc_id="chunk_karl_1",
            title="KARL Study Session",
            topic="Agentic Search",
            keywords="karl oapl agentic search compression",
            text="KARL uses OAPL off-policy RL and context compression across long search trajectories.",
            metadata={"user_id": "user_1", "source_type": "study_chat", "source_url": "chat://c1"},
        )
    ])

    mock_vs = AsyncMock()
    mock_vs.search = AsyncMock(return_value=[
        VectorSearchResult(
            doc_id="chunk_karl_1",
            text="KARL uses OAPL off-policy RL and context compression across long search trajectories.",
            metadata={"user_id": "user_1", "topic": "Agentic Search", "source_title": "KARL Study Session", "source_type": "study_chat", "source_url": "chat://c1"},
            score=0.88,
        )
    ])

    res = await run_hybrid_retrieval(
        "What did I study about KARL?",
        vector_store=mock_vs,
        graph_store=gs,
        keyword_store=bs,
        user_id="user_1",
        cfg=cfg,
    )

    assert res.analysis.intent == "study_recall"
    assert res.channel_counts["vector"] >= 1
    assert res.channel_counts["graph"] >= 1
    assert res.channel_counts["bm25"] >= 1
    assert res.sufficiency.sufficient is True
    assert any("KARL" in item.candidate.text for item in res.selected_evidence)
