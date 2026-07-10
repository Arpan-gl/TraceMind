"""
Unit tests for app.v2.agents.intent_router (Build Order Step 4).

All LLM calls are mocked — no API key required, no network access.
Tests cover:
  - keyword fast-path routing (no LLM)
  - LLM path (mocked) with valid JSON response
  - LLM path with malformed JSON → graceful degradation
  - LLM path with exception → graceful degradation to "chat"
  - Output always an IntentResult with valid route + confidence range
  - Model id read from config, never hardcoded in the router
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.v2.agents.intent_router import (
    IntentResult,
    Route,
    _keyword_route,
    classify_intent,
)
from app.v2.config_loader import V2Config, _build_v2_config, get_v2_config

# ---------------------------------------------------------------------------
# Helpers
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


@pytest.fixture(autouse=True)
def _clear_cache():
    get_v2_config.cache_clear()
    yield
    get_v2_config.cache_clear()


@pytest.fixture()
def tmp_cfg(tmp_path: Path) -> V2Config:
    import yaml
    raw = yaml.safe_load(MINIMAL_YAML)
    return _build_v2_config(raw)


# ---------------------------------------------------------------------------
# Tests: keyword fast-path (no LLM involved)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected_route", [
    ("research the Rust ownership model",             "deep_research"),
    ("Do a deep dive into transformer architectures", "deep_research"),
    ("compare Python and Go performance",             "deep_research"),
    ("write a report on LLM alignment",               "deep_research"),
    ("what is the Rust borrow checker",               "wiki_query"),
    ("who is Andrej Karpathy",                        "wiki_query"),
    ("define attention mechanism",                    "wiki_query"),
    ("hi, how are you",                               "chat"),
    ("hello there",                                   "chat"),
    ("thanks for the help",                           "chat"),
    ("can you help me debug this code",               "chat"),
])
def test_keyword_fast_path(text: str, expected_route: str):
    result = _keyword_route(text)
    assert result is not None, f"Expected fast-path for: {text!r}"
    assert result.route == expected_route
    assert result.fast_path is True
    assert result.confidence >= 0.8


def test_keyword_fast_path_returns_none_for_ambiguous():
    # Short, ambiguous query — should return None so LLM fires
    result = _keyword_route("agents")
    assert result is None


# ---------------------------------------------------------------------------
# Tests: classify_intent — fast path (no mock needed)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_classify_intent_fast_path_deep_research(tmp_cfg):
    result = await classify_intent("research the history of neural networks", cfg=tmp_cfg)
    assert result.route == "deep_research"
    assert result.fast_path is True
    assert 0.0 <= result.confidence <= 1.0


@pytest.mark.asyncio
async def test_classify_intent_fast_path_wiki(tmp_cfg):
    result = await classify_intent("what is a transformer", cfg=tmp_cfg)
    assert result.route == "wiki_query"
    assert result.fast_path is True


@pytest.mark.asyncio
async def test_classify_intent_fast_path_chat(tmp_cfg):
    result = await classify_intent("hello, can you help me", cfg=tmp_cfg)
    assert result.route == "chat"
    assert result.fast_path is True


# ---------------------------------------------------------------------------
# Tests: classify_intent — LLM path (mocked)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_llm_path_returns_deep_research(tmp_cfg):
    mock_response = {
        "route": "deep_research",
        "confidence": 0.92,
        "reasoning": "User asked for comprehensive analysis",
    }
    with patch(
        "app.v2.agents.intent_router.chat_completion_json",
        new=AsyncMock(return_value=mock_response),
    ) as mock_llm:
        result = await classify_intent("agents", cfg=tmp_cfg, skip_fast_path=True)

    assert result.route == "deep_research"
    assert result.confidence == pytest.approx(0.92)
    assert result.fast_path is False
    # Verify the model passed to LLM is cheap_model from config
    call_kwargs = mock_llm.call_args.kwargs
    assert call_kwargs["model"] == tmp_cfg.llm.cheap_model


@pytest.mark.asyncio
async def test_llm_path_returns_wiki_query(tmp_cfg):
    with patch(
        "app.v2.agents.intent_router.chat_completion_json",
        new=AsyncMock(return_value={"route": "wiki_query", "confidence": 0.85, "reasoning": ""}),
    ):
        result = await classify_intent("GPT-4", cfg=tmp_cfg, skip_fast_path=True)

    assert result.route == "wiki_query"
    assert result.fast_path is False


@pytest.mark.asyncio
async def test_llm_path_returns_chat(tmp_cfg):
    with patch(
        "app.v2.agents.intent_router.chat_completion_json",
        new=AsyncMock(return_value={"route": "chat", "confidence": 0.78, "reasoning": ""}),
    ):
        result = await classify_intent("?", cfg=tmp_cfg, skip_fast_path=True)

    assert result.route == "chat"


@pytest.mark.asyncio
async def test_llm_path_uses_cheap_model_not_default(tmp_cfg):
    """Regression: intent router must use cheap_model, not default_model."""
    with patch(
        "app.v2.agents.intent_router.chat_completion_json",
        new=AsyncMock(return_value={"route": "chat", "confidence": 0.8, "reasoning": ""}),
    ) as mock_llm:
        await classify_intent("anything", cfg=tmp_cfg, skip_fast_path=True)

    call_kwargs = mock_llm.call_args.kwargs
    assert call_kwargs["model"] == "test/cheap"
    assert call_kwargs["model"] != "test/default"


# ---------------------------------------------------------------------------
# Tests: graceful degradation
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_llm_exception_degrades_to_chat(tmp_cfg):
    """If LLM call raises, router must return 'chat' at low confidence."""
    with patch(
        "app.v2.agents.intent_router.chat_completion_json",
        new=AsyncMock(side_effect=Exception("OpenRouter timeout")),
    ):
        result = await classify_intent("something ambiguous", cfg=tmp_cfg, skip_fast_path=True)

    assert result.route == "chat"
    assert result.confidence <= 0.6  # explicitly low — caller knows it's uncertain


@pytest.mark.asyncio
async def test_llm_invalid_route_defaults_to_chat(tmp_cfg):
    """If LLM returns an unrecognised route value, clamp to 'chat'."""
    with patch(
        "app.v2.agents.intent_router.chat_completion_json",
        new=AsyncMock(return_value={"route": "INVALID_ROUTE", "confidence": 0.9, "reasoning": ""}),
    ):
        result = await classify_intent("foo", cfg=tmp_cfg, skip_fast_path=True)

    assert result.route == "chat"


@pytest.mark.asyncio
async def test_confidence_always_clamped_0_to_1(tmp_cfg):
    """Confidence from LLM must always be clamped to [0, 1]."""
    with patch(
        "app.v2.agents.intent_router.chat_completion_json",
        new=AsyncMock(return_value={"route": "chat", "confidence": 99.9, "reasoning": ""}),
    ):
        result = await classify_intent("foo", cfg=tmp_cfg, skip_fast_path=True)

    assert 0.0 <= result.confidence <= 1.0


# ---------------------------------------------------------------------------
# Tests: no hardcoded model ID in router source
# ---------------------------------------------------------------------------

def test_no_model_id_hardcoded_in_intent_router():
    """Regression guard: no literal model ID string in intent_router.py."""
    import inspect
    import app.v2.agents.intent_router as module

    source = inspect.getsource(module)
    forbidden = ["gemini", "llama", "gpt-4", "claude", "mistral", "deepseek"]
    for token in forbidden:
        assert token not in source.lower(), (
            f"Hardcoded model token '{token}' found in intent_router.py. "
            "Use cfg.llm.cheap_model instead."
        )
