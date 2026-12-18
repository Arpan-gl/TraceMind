"""Unit tests for Phase 1: SQLiteBM25Store and AutoIndex representation + optimization."""

from __future__ import annotations

import textwrap
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
import yaml

from app.v2.config_loader import _build_v2_config, get_v2_config
from app.v2.indexing.autoindex_optimizer import (
    CorpusDocument,
    ValidationExample,
    evaluate_representation,
    run_autoindex_loop,
)
from app.v2.indexing.representation_program import (
    RepresentationConfig,
    RepresentationProgram,
    load_active_representation_program,
    save_representation_program,
)
from app.v2.storage.bm25_store import SQLiteBM25Store
from app.v2.storage.keyword_store import KeywordDocument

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
async def bm25_store():
    store = SQLiteBM25Store(":memory:")
    await store.initialize()
    yield store
    await store.close()


@pytest.mark.asyncio
async def test_bm25_upsert_search_and_metadata_filter(bm25_store: SQLiteBM25Store):
    await bm25_store.upsert([
        KeywordDocument(
            doc_id="d1",
            title="Reciprocal Rank Fusion",
            topic="Hybrid Retrieval",
            keywords="rrf vector bm25 fusion",
            text="Reciprocal rank fusion combines ranked lists from dense and sparse retrievers.",
            metadata={"user_id": "u1", "source_type": "study_chat"},
        ),
        KeywordDocument(
            doc_id="d2",
            title="Distributed Raft Consensus",
            topic="Distributed Systems",
            keywords="raft leader election log",
            text="Raft splits consensus into leader election and log replication.",
            metadata={"user_id": "u2", "source_type": "document"},
        ),
    ])

    assert await bm25_store.count() == 2

    hits = await bm25_store.search("What is reciprocal rank fusion? (RRF:bm25)")
    assert len(hits) >= 1
    assert hits[0].doc_id == "d1"
    assert 0.0 < hits[0].score <= 1.0

    # User scoping filter isolates u2
    u2_hits = await bm25_store.search("fusion consensus", filter_metadata={"user_id": "u2"})
    assert [h.doc_id for h in u2_hits] == ["d2"]

    await bm25_store.delete(["d1"])
    assert await bm25_store.count() == 1


def test_representation_program_transforms_and_acronyms():
    cfg = RepresentationConfig(
        program_id="test_prog",
        version=2,
        max_chunk_words=60,
        overlap_words=10,
        synonym_rules={"k8s": "kubernetes orchestration"},
    )
    prog = RepresentationProgram(cfg)
    raw = (
        "Cookie Policy: accept cookies\n"
        "<p>We study <b>k8s</b> and GraphRAG with `BM25Store` using $\\alpha + \\beta$.</p> "
        "See https://example.com/docs for details."
    )
    chunks = prog.transform_document(
        raw,
        title="Kubernetes Study Notes",
        topic="k8s",
        source_type="study_chat",
        source_url="chat://conv1",
        metadata={"user_id": "u1"},
    )
    assert len(chunks) == 1
    c = chunks[0]
    assert "Cookie Policy" not in c.raw_text
    assert "https://example.com" not in c.raw_text
    assert "[Topic: k8s | Title: Kubernetes Study Notes | Source: study_chat]" in c.represented_text
    assert "kubernetes" in c.keywords
    assert "orchestration" in c.keywords
    assert "bm25" in c.keywords
    assert c.metadata["user_id"] == "u1"
    assert c.metadata["program_id"] == "test_prog"


@pytest.mark.asyncio
async def test_save_and_load_representation_program(tmp_path):
    db_file = str(tmp_path / "prog.db")
    cfg = RepresentationConfig(program_id="prog_v3", version=3, topic_boost_repeat=2)
    await save_representation_program(db_file, cfg, score=0.91)
    loaded = await load_active_representation_program(db_file)
    assert loaded.program_id == "prog_v3"
    assert loaded.version == 3
    assert loaded.topic_boost_repeat == 2


@pytest.mark.asyncio
async def test_autoindex_loop_improves_on_acronym_gap(cfg, tmp_path):
    corpus = [
        CorpusDocument(
            doc_id="doc_oapl",
            title="Policy Lagged Optimization",
            topic="Reinforcement Learning",
            text="The framework handles 400 gradient steps of lag without importance sampling.",
        ),
        CorpusDocument(
            doc_id="doc_other",
            title="PostgreSQL Indexing",
            topic="Databases",
            text="B-tree indexes speed up equality and range predicates on relational tables.",
        ),
    ]
    val_queries = [
        ValidationExample(query="What handles gradient steps of lag without importance sampling?", relevant_doc_ids=["doc_oapl"]),
        ValidationExample(query="Explain B-tree indexes in PostgreSQL", relevant_doc_ids=["doc_other"]),
    ]

    initial = RepresentationConfig(program_id="base_v1", version=1, expand_acronyms=False, split_identifiers=False)
    baseline = await evaluate_representation(initial, corpus, val_queries)
    assert baseline.recall_at_k > 0.0

    # Test with an explicit acronym mismatch where baseline misses doc_k8s completely
    corpus_acronym = [
        CorpusDocument(
            doc_id="doc_k8s",
            title="k8s Engine",
            topic="k8s",
            text="k8s places workloads across worker nodes using kubelet.",
        ),
        CorpusDocument(
            doc_id="doc_sql",
            title="SQL Joins",
            topic="Databases",
            text="Inner joins match rows across primary and foreign keys.",
        ),
    ]
    val_acronym = [
        ValidationExample(query="kubernetes orchestration", relevant_doc_ids=["doc_k8s"]),
        ValidationExample(query="SQL inner joins", relevant_doc_ids=["doc_sql"]),
    ]

    analysis_mock = AsyncMock(return_value={
        "summary": "Query uses kubernetes orchestration while document only uses k8s.",
        "patterns": ["acronym_mismatch"],
        "missing_terms": ["k8s:kubernetes orchestration"],
    })
    synth_mock = AsyncMock(return_value={
        "max_chunk_words": 200,
        "overlap_words": 32,
        "topic_boost_repeat": 2,
        "split_identifiers": True,
        "expand_acronyms": True,
        "normalize_latex": True,
        "synonym_rules": {"k8s": "kubernetes orchestration"},
    })

    cfg.openrouter_api_key = "test-key"
    with patch("app.v2.indexing.autoindex_optimizer.chat_completion_json", side_effect=[analysis_mock.return_value, synth_mock.return_value]):
        db_file = str(tmp_path / "autoindex.db")
        res = await run_autoindex_loop(
            corpus_acronym,
            val_acronym,
            initial_config=initial,
            max_iterations=1,
            persist_db_path=db_file,
            cfg=cfg,
        )

    assert res.improved is True
    assert res.best_metrics.composite_score > res.baseline_metrics.composite_score
    assert res.best_config.synonym_rules.get("k8s") == "kubernetes orchestration"
    loaded = await load_active_representation_program(db_file)
    assert loaded.program_id == res.best_config.program_id
