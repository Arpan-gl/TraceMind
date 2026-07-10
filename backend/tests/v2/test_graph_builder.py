"""
Unit tests for app.v2.agents.graph_builder (Build Order Step 10).

GraphStore and VectorStore are mocked — no real DB.
Tests cover:
  - Entity nodes upserted for each extracted entity
  - Relation edges upserted (only when both endpoints exist)
  - VectorStore batch upsert called once with all chunk docs
  - VectorDocument has node_id metadata linking chunk→graph
  - GraphBuildResult counts correct
  - GraphStore upsert_node failure → logged, skipped, rest continues
  - VectorStore upsert failure → logged, chunks_indexed=0, no raise
  - Empty chunks → GraphBuildResult(0, 0, 0)
  - Uses GraphStore + VectorStore interfaces (never direct Chroma/SQLite)
"""

from __future__ import annotations

import textwrap
from unittest.mock import AsyncMock, call, patch

import pytest
import yaml

from app.v2.agents.graph_builder import GraphBuildResult, build_graph
from app.v2.agents.processor import (
    ExtractedEntity,
    ExtractedRelation,
    ProcessedChunk,
)
from app.v2.config_loader import _build_v2_config, get_v2_config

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
      max_results: 10
      timeout_seconds: 15
    crawl:
      timeout_seconds: 20
      max_bytes: 500000
    research:
      query_rounds: 2
      subquestions_per_round: 4
      top_k_full_scrape: 5
      max_revision_rounds: 2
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
def _clear_cache():
    get_v2_config.cache_clear()
    yield
    get_v2_config.cache_clear()


@pytest.fixture()
def cfg():
    return _build_v2_config(yaml.safe_load(MINIMAL_YAML))


@pytest.fixture()
def mock_gs():
    gs = AsyncMock()
    gs.upsert_node = AsyncMock(return_value=None)
    gs.upsert_edge = AsyncMock(return_value=None)
    return gs


@pytest.fixture()
def mock_vs():
    vs = AsyncMock()
    vs.upsert = AsyncMock(return_value=None)
    return vs


def make_chunk(
    chunk_id: str = "abc123",
    text: str = "Rust is a systems language.",
    url: str = "https://ex.com",
    source_type: str = "web",
    entities: list | None = None,
    relations: list | None = None,
    chunk_index: int = 0,
    metadata: dict | None = None,
) -> ProcessedChunk:
    return ProcessedChunk(
        chunk_id=chunk_id,
        text=text,
        source_url=url,
        source_type=source_type,
        chunk_index=chunk_index,
        metadata=metadata or {"topic": "Rust programming", "source_title": "Rust Guide"},
        entities=entities or [],
        relations=relations or [],
    )


def make_entity(label: str, etype: str = "Technology", conf: float = 0.9) -> ExtractedEntity:
    return ExtractedEntity(label=label, entity_type=etype, confidence=conf)


def make_relation(src: str, tgt: str, rtype: str = "RELATED_TO", conf: float = 0.8) -> ExtractedRelation:
    return ExtractedRelation(source_label=src, relation_type=rtype,
                              target_label=tgt, confidence=conf)


# ---------------------------------------------------------------------------
# Tests: empty input
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_build_graph_empty_input(cfg, mock_gs, mock_vs):
    result = await build_graph([], graph_store=mock_gs, vector_store=mock_vs, cfg=cfg)
    assert result == GraphBuildResult(nodes_added=0, edges_added=0, chunks_indexed=0)
    mock_gs.upsert_node.assert_not_called()
    mock_gs.upsert_edge.assert_not_called()
    mock_vs.upsert.assert_not_called()


# ---------------------------------------------------------------------------
# Tests: entity nodes upserted
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_entity_nodes_are_upserted(cfg, mock_gs, mock_vs):
    chunk = make_chunk(
        entities=[make_entity("Rust"), make_entity("Mozilla", "Organization")],
    )
    result = await build_graph([chunk], graph_store=mock_gs, vector_store=mock_vs, cfg=cfg)

    assert mock_gs.upsert_node.call_count == 2
    assert result.nodes_added == 2


@pytest.mark.asyncio
async def test_entity_node_type_set_correctly(cfg, mock_gs, mock_vs):
    chunk = make_chunk(entities=[make_entity("GPT-4", "Technology")])
    await build_graph([chunk], graph_store=mock_gs, vector_store=mock_vs, cfg=cfg)

    node_arg = mock_gs.upsert_node.call_args[0][0]
    assert node_arg.node_type == "Technology"
    assert node_arg.label == "GPT-4"


@pytest.mark.asyncio
async def test_empty_label_entity_skipped(cfg, mock_gs, mock_vs):
    chunk = make_chunk(entities=[make_entity("")])  # empty label
    result = await build_graph([chunk], graph_store=mock_gs, vector_store=mock_vs, cfg=cfg)
    mock_gs.upsert_node.assert_not_called()
    assert result.nodes_added == 0


# ---------------------------------------------------------------------------
# Tests: relation edges upserted
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_relation_edges_upserted(cfg, mock_gs, mock_vs):
    chunk = make_chunk(
        entities=[make_entity("Rust"), make_entity("Mozilla", "Organization")],
        relations=[make_relation("Rust", "Mozilla", "CREATED_BY")],
    )
    result = await build_graph([chunk], graph_store=mock_gs, vector_store=mock_vs, cfg=cfg)

    assert mock_gs.upsert_edge.call_count == 1
    assert result.edges_added == 1


@pytest.mark.asyncio
async def test_relation_with_unknown_endpoint_skipped(cfg, mock_gs, mock_vs):
    """Relation referencing entity not in entities list must be skipped."""
    chunk = make_chunk(
        entities=[make_entity("Rust")],
        relations=[make_relation("Rust", "Ghost", "RELATED_TO")],
    )
    result = await build_graph([chunk], graph_store=mock_gs, vector_store=mock_vs, cfg=cfg)
    mock_gs.upsert_edge.assert_not_called()
    assert result.edges_added == 0


# ---------------------------------------------------------------------------
# Tests: VectorStore indexing
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_vector_store_upsert_called_once(cfg, mock_gs, mock_vs):
    chunks = [make_chunk(chunk_id="c1"), make_chunk(chunk_id="c2", url="https://b.com")]
    await build_graph(chunks, graph_store=mock_gs, vector_store=mock_vs, cfg=cfg)

    mock_vs.upsert.assert_called_once()
    docs = mock_vs.upsert.call_args[0][0]
    assert len(docs) == 2


@pytest.mark.asyncio
async def test_vector_doc_has_node_id_metadata(cfg, mock_gs, mock_vs):
    chunk = make_chunk(entities=[make_entity("Rust")])
    await build_graph([chunk], graph_store=mock_gs, vector_store=mock_vs, cfg=cfg)

    docs = mock_vs.upsert.call_args[0][0]
    assert len(docs) == 1
    assert "node_id" in docs[0].metadata
    assert docs[0].metadata["node_id"] != ""


@pytest.mark.asyncio
async def test_vector_doc_chunk_with_no_entities_has_empty_node_id(cfg, mock_gs, mock_vs):
    chunk = make_chunk(entities=[])  # no entities
    await build_graph([chunk], graph_store=mock_gs, vector_store=mock_vs, cfg=cfg)

    docs = mock_vs.upsert.call_args[0][0]
    assert docs[0].metadata["node_id"] == ""


@pytest.mark.asyncio
async def test_chunks_indexed_count_correct(cfg, mock_gs, mock_vs):
    chunks = [make_chunk(chunk_id=f"c{i}") for i in range(4)]
    result = await build_graph(chunks, graph_store=mock_gs, vector_store=mock_vs, cfg=cfg)
    assert result.chunks_indexed == 4


# ---------------------------------------------------------------------------
# Tests: graceful degradation
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_graph_store_node_failure_does_not_crash(cfg, mock_gs, mock_vs):
    mock_gs.upsert_node = AsyncMock(side_effect=Exception("DB error"))
    chunk = make_chunk(entities=[make_entity("Rust")])
    result = await build_graph([chunk], graph_store=mock_gs, vector_store=mock_vs, cfg=cfg)
    assert result.nodes_added == 0  # failed, but no crash


@pytest.mark.asyncio
async def test_vector_store_failure_does_not_crash(cfg, mock_gs, mock_vs):
    mock_vs.upsert = AsyncMock(side_effect=Exception("Chroma error"))
    chunk = make_chunk()
    result = await build_graph([chunk], graph_store=mock_gs, vector_store=mock_vs, cfg=cfg)
    assert result.chunks_indexed == 0  # failed, but no crash


@pytest.mark.asyncio
async def test_graph_store_edge_failure_does_not_crash(cfg, mock_gs, mock_vs):
    mock_gs.upsert_edge = AsyncMock(side_effect=Exception("DB error"))
    chunk = make_chunk(
        entities=[make_entity("Rust"), make_entity("Mozilla", "Organization")],
        relations=[make_relation("Rust", "Mozilla")],
    )
    result = await build_graph([chunk], graph_store=mock_gs, vector_store=mock_vs, cfg=cfg)
    assert result.edges_added == 0  # edge failed, but nodes still added
    assert result.nodes_added == 2


# ---------------------------------------------------------------------------
# Tests: GraphBuildResult shape
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_graph_build_result_shape(cfg, mock_gs, mock_vs):
    chunk = make_chunk(
        entities=[make_entity("Rust"), make_entity("Mozilla", "Organization")],
        relations=[make_relation("Rust", "Mozilla")],
    )
    result = await build_graph([chunk], graph_store=mock_gs, vector_store=mock_vs, cfg=cfg)

    assert isinstance(result, GraphBuildResult)
    assert result.nodes_added == 2
    assert result.edges_added == 1
    assert result.chunks_indexed == 1
