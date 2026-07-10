"""
Unit tests for app.v2.agents.chat_agent (Build Order Step 5).

All external calls (VectorStore, GraphStore, LLM) are mocked.
No API key, no network, no real DB required.

Tests cover:
  - Empty wiki → needs_research=True, grounded=False
  - High-score hit → grounded=True, answer from LLM
  - Low-score hit → needs_research=True (below threshold)
  - Graph 1-hop neighbours fetched for top hit
  - LLM exception → safe error message, not a crash
  - VectorStore exception → graceful degradation
  - Model used is default_model (not cheap_model)
  - History (last 3 turns) passed into LLM messages
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.v2.agents.chat_agent import (
    CONFIDENCE_THRESHOLD,
    ChatResult,
    chat,
)
from app.v2.config_loader import _build_v2_config, get_v2_config
from app.v2.storage.graph_store import GraphSearchResult, Node
from app.v2.storage.vector_store import VectorSearchResult

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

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

import yaml as _yaml


@pytest.fixture(autouse=True)
def _clear_cache():
    get_v2_config.cache_clear()
    yield
    get_v2_config.cache_clear()


@pytest.fixture()
def cfg():
    return _build_v2_config(_yaml.safe_load(MINIMAL_YAML))


def make_hit(score: float, doc_id: str = "w1", node_id: str = "") -> VectorSearchResult:
    return VectorSearchResult(
        doc_id=doc_id,
        text="Rust ownership is a memory management model...",
        metadata={"title": "Rust Ownership", "node_id": node_id},
        score=score,
    )


def make_graph_result(label: str) -> GraphSearchResult:
    return GraphSearchResult(
        node=Node(node_id="n1", node_type="Concept", label=label),
        score=0.9,
        hops=1,
    )


# ---------------------------------------------------------------------------
# Tests: empty wiki → needs_research=True
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_empty_wiki_sets_needs_research(cfg):
    mock_vs = AsyncMock()
    mock_vs.search = AsyncMock(return_value=[])   # empty wiki
    mock_gs = AsyncMock()

    with patch("app.v2.agents.chat_agent.chat_completion", new=AsyncMock(return_value="Best-effort answer")):
        result = await chat("What is Rust?", vector_store=mock_vs, graph_store=mock_gs, cfg=cfg)

    assert result.needs_research is True
    assert result.grounded is False
    assert result.sources_used == []


@pytest.mark.asyncio
async def test_empty_wiki_still_returns_answer(cfg):
    """Even with empty wiki, agent must return an answer, not raise."""
    mock_vs = AsyncMock()
    mock_vs.search = AsyncMock(return_value=[])
    mock_gs = AsyncMock()

    with patch("app.v2.agents.chat_agent.chat_completion", new=AsyncMock(return_value="General answer")):
        result = await chat("What is Rust?", vector_store=mock_vs, graph_store=mock_gs, cfg=cfg)

    assert isinstance(result.answer, str)
    assert len(result.answer) > 0


# ---------------------------------------------------------------------------
# Tests: high-score wiki hit → grounded answer
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_high_score_hit_sets_grounded(cfg):
    mock_vs = AsyncMock()
    mock_vs.search = AsyncMock(return_value=[make_hit(score=0.85)])
    mock_gs = AsyncMock()
    mock_gs.neighbors = AsyncMock(return_value=[])

    with patch("app.v2.agents.chat_agent.chat_completion", new=AsyncMock(return_value="Grounded answer")):
        result = await chat("What is Rust?", vector_store=mock_vs, graph_store=mock_gs, cfg=cfg)

    assert result.grounded is True
    assert result.needs_research is False
    assert "Rust Ownership" in result.sources_used


@pytest.mark.asyncio
async def test_low_score_hit_sets_needs_research(cfg):
    """Score just below threshold → treat as wiki miss."""
    mock_vs = AsyncMock()
    mock_vs.search = AsyncMock(return_value=[make_hit(score=CONFIDENCE_THRESHOLD - 0.01)])
    mock_gs = AsyncMock()

    with patch("app.v2.agents.chat_agent.chat_completion", new=AsyncMock(return_value="...")):
        result = await chat("something obscure", vector_store=mock_vs, graph_store=mock_gs, cfg=cfg)

    assert result.needs_research is True
    assert result.grounded is False


# ---------------------------------------------------------------------------
# Tests: graph 1-hop traversal
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_graph_neighbors_called_for_top_hit(cfg):
    """When a hit has a node_id, neighbors() should be called once."""
    mock_vs = AsyncMock()
    mock_vs.search = AsyncMock(return_value=[make_hit(score=0.9, node_id="node-abc")])
    mock_gs = AsyncMock()
    mock_gs.neighbors = AsyncMock(return_value=[make_graph_result("Borrow Checker")])

    with patch("app.v2.agents.chat_agent.chat_completion", new=AsyncMock(return_value="answer")):
        await chat("What is Rust?", vector_store=mock_vs, graph_store=mock_gs, cfg=cfg)

    mock_gs.neighbors.assert_called_once_with("node-abc", hops=1)


@pytest.mark.asyncio
async def test_graph_neighbors_not_called_if_no_node_id(cfg):
    """If the top hit has no node_id metadata, skip graph traversal."""
    mock_vs = AsyncMock()
    mock_vs.search = AsyncMock(return_value=[make_hit(score=0.9, node_id="")])
    mock_gs = AsyncMock()
    mock_gs.neighbors = AsyncMock(return_value=[])

    with patch("app.v2.agents.chat_agent.chat_completion", new=AsyncMock(return_value="answer")):
        await chat("What is Rust?", vector_store=mock_vs, graph_store=mock_gs, cfg=cfg)

    mock_gs.neighbors.assert_not_called()


@pytest.mark.asyncio
async def test_graph_neighbors_failure_is_non_fatal(cfg):
    """Graph traversal error must not crash the chat response."""
    mock_vs = AsyncMock()
    mock_vs.search = AsyncMock(return_value=[make_hit(score=0.9, node_id="n1")])
    mock_gs = AsyncMock()
    mock_gs.neighbors = AsyncMock(side_effect=Exception("DB error"))

    with patch("app.v2.agents.chat_agent.chat_completion", new=AsyncMock(return_value="answer")):
        result = await chat("What is Rust?", vector_store=mock_vs, graph_store=mock_gs, cfg=cfg)

    assert isinstance(result.answer, str)  # did not crash


# ---------------------------------------------------------------------------
# Tests: graceful degradation
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_vector_store_exception_degrades_gracefully(cfg):
    mock_vs = AsyncMock()
    mock_vs.search = AsyncMock(side_effect=Exception("Chroma crashed"))
    mock_gs = AsyncMock()

    with patch("app.v2.agents.chat_agent.chat_completion", new=AsyncMock(return_value="fallback")):
        result = await chat("question", vector_store=mock_vs, graph_store=mock_gs, cfg=cfg)

    assert result.needs_research is True   # treated same as wiki miss


@pytest.mark.asyncio
async def test_llm_exception_returns_safe_message(cfg):
    mock_vs = AsyncMock()
    mock_vs.search = AsyncMock(return_value=[])
    mock_gs = AsyncMock()

    with patch("app.v2.agents.chat_agent.chat_completion", new=AsyncMock(side_effect=Exception("timeout"))):
        result = await chat("question", vector_store=mock_vs, graph_store=mock_gs, cfg=cfg)

    assert "error" in result.answer.lower()   # explicit error message, not a crash


# ---------------------------------------------------------------------------
# Tests: model tier + history
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_uses_default_model_not_cheap(cfg):
    """Regression: chat agent must use default_model, not cheap_model."""
    mock_vs = AsyncMock()
    mock_vs.search = AsyncMock(return_value=[])
    mock_gs = AsyncMock()

    with patch(
        "app.v2.agents.chat_agent.chat_completion",
        new=AsyncMock(return_value="answer"),
    ) as mock_llm:
        await chat("question", vector_store=mock_vs, graph_store=mock_gs, cfg=cfg)

    call_kwargs = mock_llm.call_args.kwargs
    assert call_kwargs["model"] == "test/default"
    assert call_kwargs["model"] != "test/cheap"


@pytest.mark.asyncio
async def test_history_included_in_messages(cfg):
    """Last turns of history must be injected into the LLM messages."""
    history = [
        {"role": "user", "content": "Previous question"},
        {"role": "assistant", "content": "Previous answer"},
    ]
    mock_vs = AsyncMock()
    mock_vs.search = AsyncMock(return_value=[])
    mock_gs = AsyncMock()

    captured_messages = []

    async def capture(*args, **kwargs):
        captured_messages.extend(args[0])
        return "answer"

    with patch("app.v2.agents.chat_agent.chat_completion", new=capture):
        await chat("new question", history=history, vector_store=mock_vs, graph_store=mock_gs, cfg=cfg)

    roles = [m["role"] for m in captured_messages]
    # system + prior user + prior assistant + current user
    assert "system" in roles
    assert roles.count("user") >= 2


# ---------------------------------------------------------------------------
# Tests: ChatResult shape
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_chat_result_has_correct_shape(cfg):
    mock_vs = AsyncMock()
    mock_vs.search = AsyncMock(return_value=[make_hit(0.8)])
    mock_gs = AsyncMock()
    mock_gs.neighbors = AsyncMock(return_value=[])

    with patch("app.v2.agents.chat_agent.chat_completion", new=AsyncMock(return_value="The answer")):
        result = await chat("q", vector_store=mock_vs, graph_store=mock_gs, cfg=cfg)

    assert isinstance(result, ChatResult)
    assert isinstance(result.answer, str)
    assert isinstance(result.grounded, bool)
    assert isinstance(result.needs_research, bool)
    assert isinstance(result.sources_used, list)
    assert isinstance(result.wiki_scores, list)
