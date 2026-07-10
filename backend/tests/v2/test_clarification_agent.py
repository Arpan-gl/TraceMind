"""
Unit tests for app.v2.agents.clarification_agent (Build Order Step 6a).

All LLM calls mocked. Tests cover:
  - Heuristic fast-path: long/scoped topics pass through without LLM
  - Heuristic: short, bare topics trigger LLM
  - LLM says needs_clarification=True → question returned
  - LLM says needs_clarification=False → pass_through
  - LLM forgets question field → safe default generated
  - LLM exception → pass-through (no crash)
  - Model used is cheap_model
"""

from __future__ import annotations

import textwrap
from unittest.mock import AsyncMock, patch

import pytest
import yaml

from app.v2.agents.clarification_agent import (
    ClarificationResult,
    _is_ambiguous,
    maybe_clarify,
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


# ---------------------------------------------------------------------------
# Tests: _is_ambiguous heuristic
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("topic,expected", [
    ("agents",                                    True),   # single bare word
    ("ML",                                        True),   # short acronym
    ("deep learning",                             True),   # 2 words, no scope
    ("Rust ownership model in systems programming", False), # long
    ("LLMs in finance 2024",                      False), # has "in" + year
    ("Python vs Go performance",                  False), # has "vs"
    ("transformer architecture overview",         False), # has "architecture"
    ("AI agents for financial trading",           False), # has "for"
    ("neural networks",                           True),  # short, no qualifier
])
def test_is_ambiguous(topic: str, expected: bool):
    assert _is_ambiguous(topic) == expected


# ---------------------------------------------------------------------------
# Tests: heuristic fast-path (no LLM)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_specific_topic_passes_through_without_llm(cfg):
    with patch("app.v2.agents.clarification_agent.chat_completion_json") as mock_llm:
        result = await maybe_clarify("Rust ownership model in embedded systems", cfg=cfg)

    mock_llm.assert_not_called()
    assert result.needs_clarification is False
    assert result.pass_through_topic == "Rust ownership model in embedded systems"


# ---------------------------------------------------------------------------
# Tests: LLM path — needs clarification
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ambiguous_topic_gets_clarification(cfg):
    mock_response = {
        "needs_clarification": True,
        "question": "Are you interested in AI agents, software agents, or autonomous agents?",
        "reasoning": "Topic 'agents' is highly ambiguous.",
    }
    with patch(
        "app.v2.agents.clarification_agent.chat_completion_json",
        new=AsyncMock(return_value=mock_response),
    ):
        result = await maybe_clarify("agents", cfg=cfg)

    assert result.needs_clarification is True
    assert "agent" in result.question.lower()
    assert result.pass_through_topic == ""


@pytest.mark.asyncio
async def test_llm_no_clarification_needed(cfg):
    mock_response = {
        "needs_clarification": False,
        "question": "",
        "reasoning": "Topic is specific enough.",
    }
    with patch(
        "app.v2.agents.clarification_agent.chat_completion_json",
        new=AsyncMock(return_value=mock_response),
    ):
        result = await maybe_clarify("ML", cfg=cfg, force=True)

    assert result.needs_clarification is False
    assert result.question == ""
    assert result.pass_through_topic == "ML"


@pytest.mark.asyncio
async def test_llm_missing_question_field_gets_safe_default(cfg):
    """If LLM says needs_clarification=True but forgets question, generate default."""
    mock_response = {
        "needs_clarification": True,
        "question": "",   # forgot the question
        "reasoning": "Vague.",
    }
    with patch(
        "app.v2.agents.clarification_agent.chat_completion_json",
        new=AsyncMock(return_value=mock_response),
    ):
        result = await maybe_clarify("agents", cfg=cfg)

    assert result.needs_clarification is True
    assert len(result.question) > 0   # safe default was generated


@pytest.mark.asyncio
async def test_llm_exception_passes_through(cfg):
    """LLM failure must not block the pipeline — pass through the topic."""
    with patch(
        "app.v2.agents.clarification_agent.chat_completion_json",
        new=AsyncMock(side_effect=Exception("timeout")),
    ):
        result = await maybe_clarify("agents", cfg=cfg)

    assert result.needs_clarification is False
    assert result.pass_through_topic == "agents"


@pytest.mark.asyncio
async def test_uses_cheap_model(cfg):
    mock_response = {"needs_clarification": False, "question": "", "reasoning": ""}
    with patch(
        "app.v2.agents.clarification_agent.chat_completion_json",
        new=AsyncMock(return_value=mock_response),
    ) as mock_llm:
        await maybe_clarify("agents", cfg=cfg)

    call_kwargs = mock_llm.call_args.kwargs
    assert call_kwargs["model"] == "test/cheap"
