"""
Unit tests for app.v2.agents.research_planner (Build Order Step 6b).

All LLM calls mocked. Tests cover:
  - Valid plan with sub-questions, adapters, round_count
  - Adapter validation: always includes 'web', strips invalid entries
  - round_count capped at config.research.query_rounds
  - LLM exception → fallback plan (always viable, always has 'web')
  - Model used is default_model (not cheap)
  - low_confidence flag forwarded correctly
  - ResearchPlan shape invariants
"""

from __future__ import annotations

import textwrap
from unittest.mock import AsyncMock, patch

import pytest
import yaml

from app.v2.agents.research_planner import (
    ResearchPlan,
    VALID_ADAPTERS,
    _fallback_plan,
    _validate_adapters,
    plan_research,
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
# Tests: _validate_adapters helper
# ---------------------------------------------------------------------------

def test_validate_adapters_keeps_valid():
    assert set(_validate_adapters(["web", "github"])) == {"web", "github"}


def test_validate_adapters_strips_invalid():
    result = _validate_adapters(["web", "INVALID", "paper"])
    assert "INVALID" not in result
    assert "web" in result
    assert "paper" in result


def test_validate_adapters_always_includes_web():
    result = _validate_adapters(["github", "paper"])
    assert "web" in result


def test_validate_adapters_empty_input_gives_web():
    result = _validate_adapters([])
    assert result == ["web"]


# ---------------------------------------------------------------------------
# Tests: _fallback_plan
# ---------------------------------------------------------------------------

def test_fallback_plan_is_always_viable(cfg):
    plan = _fallback_plan("quantum computing", cfg)
    assert isinstance(plan, ResearchPlan)
    assert len(plan.sub_questions) >= 1
    assert "web" in plan.source_adapters
    assert plan.round_count >= 1


# ---------------------------------------------------------------------------
# Tests: plan_research — successful LLM response
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_plan_research_returns_plan(cfg):
    mock_response = {
        "sub_questions": [
            "What is the Rust ownership model?",
            "How does Rust prevent memory leaks?",
            "What are the trade-offs of Rust ownership vs GC?",
        ],
        "source_adapters": ["web", "github"],
        "round_count": 2,
        "low_confidence": False,
        "reasoning": "Rust is a specific technical topic.",
    }
    with patch(
        "app.v2.agents.research_planner.chat_completion_json",
        new=AsyncMock(return_value=mock_response),
    ):
        plan = await plan_research("Rust ownership model", cfg=cfg)

    assert isinstance(plan, ResearchPlan)
    assert len(plan.sub_questions) == 3
    assert "web" in plan.source_adapters
    assert "github" in plan.source_adapters
    assert plan.round_count == 2
    assert plan.low_confidence is False


@pytest.mark.asyncio
async def test_plan_includes_paper_adapter_for_ml(cfg):
    mock_response = {
        "sub_questions": ["What are transformer architectures?"],
        "source_adapters": ["web", "paper"],
        "round_count": 2,
        "low_confidence": False,
        "reasoning": "ML topic needs paper search.",
    }
    with patch(
        "app.v2.agents.research_planner.chat_completion_json",
        new=AsyncMock(return_value=mock_response),
    ):
        plan = await plan_research("transformer attention mechanisms", cfg=cfg)

    assert "paper" in plan.source_adapters


@pytest.mark.asyncio
async def test_round_count_capped_at_config_max(cfg):
    """LLM requesting round_count=5 must be capped at cfg.research.query_rounds=2."""
    mock_response = {
        "sub_questions": ["q1"],
        "source_adapters": ["web"],
        "round_count": 5,   # over the limit
        "low_confidence": False,
        "reasoning": "",
    }
    with patch(
        "app.v2.agents.research_planner.chat_completion_json",
        new=AsyncMock(return_value=mock_response),
    ):
        plan = await plan_research("topic", cfg=cfg)

    assert plan.round_count <= cfg.research.query_rounds


@pytest.mark.asyncio
async def test_low_confidence_flag_forwarded(cfg):
    mock_response = {
        "sub_questions": ["q1"],
        "source_adapters": ["web"],
        "round_count": 2,
        "low_confidence": True,
        "reasoning": "Too vague.",
    }
    with patch(
        "app.v2.agents.research_planner.chat_completion_json",
        new=AsyncMock(return_value=mock_response),
    ):
        plan = await plan_research("?", cfg=cfg)

    assert plan.low_confidence is True


@pytest.mark.asyncio
async def test_empty_sub_questions_falls_back_to_defaults(cfg):
    """If LLM returns empty sub_questions, use fallback defaults."""
    mock_response = {
        "sub_questions": [],   # empty
        "source_adapters": ["web"],
        "round_count": 2,
        "low_confidence": False,
        "reasoning": "",
    }
    with patch(
        "app.v2.agents.research_planner.chat_completion_json",
        new=AsyncMock(return_value=mock_response),
    ):
        plan = await plan_research("Rust", cfg=cfg)

    assert len(plan.sub_questions) >= 1


# ---------------------------------------------------------------------------
# Tests: graceful degradation
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_llm_exception_returns_fallback_plan(cfg):
    with patch(
        "app.v2.agents.research_planner.chat_completion_json",
        new=AsyncMock(side_effect=Exception("network error")),
    ):
        plan = await plan_research("quantum computing", cfg=cfg)

    assert isinstance(plan, ResearchPlan)
    assert "web" in plan.source_adapters
    assert len(plan.sub_questions) >= 1


# ---------------------------------------------------------------------------
# Tests: model tier
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_uses_default_model_not_cheap(cfg):
    mock_response = {
        "sub_questions": ["q1"],
        "source_adapters": ["web"],
        "round_count": 2,
        "low_confidence": False,
        "reasoning": "",
    }
    with patch(
        "app.v2.agents.research_planner.chat_completion_json",
        new=AsyncMock(return_value=mock_response),
    ) as mock_llm:
        await plan_research("Rust", cfg=cfg)

    call_kwargs = mock_llm.call_args.kwargs
    assert call_kwargs["model"] == "test/default"
    assert call_kwargs["model"] != "test/cheap"


# ---------------------------------------------------------------------------
# Tests: ResearchPlan invariants
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_plan_always_has_web_adapter(cfg):
    """Even if LLM forgets 'web', it must be in the plan."""
    mock_response = {
        "sub_questions": ["q1"],
        "source_adapters": ["github"],   # forgot web
        "round_count": 2,
        "low_confidence": False,
        "reasoning": "",
    }
    with patch(
        "app.v2.agents.research_planner.chat_completion_json",
        new=AsyncMock(return_value=mock_response),
    ):
        plan = await plan_research("topic", cfg=cfg)

    assert "web" in plan.source_adapters


@pytest.mark.asyncio
async def test_plan_adapters_are_all_valid(cfg):
    mock_response = {
        "sub_questions": ["q1"],
        "source_adapters": ["web", "INVALID_SOURCE"],
        "round_count": 2,
        "low_confidence": False,
        "reasoning": "",
    }
    with patch(
        "app.v2.agents.research_planner.chat_completion_json",
        new=AsyncMock(return_value=mock_response),
    ):
        plan = await plan_research("topic", cfg=cfg)

    for adapter in plan.source_adapters:
        assert adapter in VALID_ADAPTERS
