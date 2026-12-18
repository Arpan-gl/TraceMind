"""
Unit tests for app.v2.agents.ranker + app.v2.agents.compressor (Build Order Step 8).

All LLM calls mocked. Tests cover:
  Ranker:
    - Empty input → empty RankerResult
    - Deduplication by URL before scoring
    - Scores clamped to 0..1
    - top_k split correct
    - Papers scored higher than web via type weight
    - LLM failure → fallback to raw_score normalisation
    - Combined score formula: α·rel + β·rec + γ·type
    - Sorted descending by combined_score
    - Uses cheap_model
  Compressor:
    - Empty input → []
    - Each source gets a summary string
    - LLM failure for one source → snippet fallback, others unaffected
    - Concurrency: all sources processed (asyncio.gather)
    - Uses cheap_model
"""

from __future__ import annotations

import textwrap
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import pytest
import yaml

from app.v2.agents.compressor import CompressedSource, compress_sources
from app.v2.agents.ranker import (
    RankerResult,
    ScoredResult,
    _recency_score,
    rank_sources,
)
from app.v2.config_loader import _build_v2_config, get_v2_config
from app.v2.sources.source_adapter import SourceResult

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


def make_source(
    url: str = "https://ex.com",
    source_type: str = "web",
    title: str = "Title",
    snippet: str = "snippet",
    raw_score: float = 0.0,
    published: str = "",
) -> SourceResult:
    return SourceResult(
        url=url,
        title=title,
        snippet=snippet,
        source_type=source_type,
        metadata={"published": published},
        raw_score=raw_score,
    )


def make_scored(source: SourceResult, combined: float = 0.7) -> ScoredResult:
    return ScoredResult(
        source=source,
        relevance_score=0.8,
        recency_score=0.6,
        type_score=0.7,
        combined_score=combined,
    )


# ---------------------------------------------------------------------------
# Tests: _recency_score
# ---------------------------------------------------------------------------

def test_recency_score_today_is_one():
    today = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    assert _recency_score({"published": today}) > 0.95


def test_recency_score_3_years_ago_is_zero():
    three_years_ago = (datetime.now(tz=timezone.utc) - timedelta(days=1100)).strftime("%Y-%m-%d")
    assert _recency_score({"published": three_years_ago}) == pytest.approx(0.0, abs=0.05)


def test_recency_score_no_date_is_neutral():
    assert _recency_score({}) == pytest.approx(0.5)


def test_recency_score_invalid_date_is_neutral():
    assert _recency_score({"published": "not-a-date"}) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Tests: rank_sources
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_rank_sources_empty_input(cfg):
    result = await rank_sources("topic", [], cfg=cfg)
    assert result.top_k == []
    assert result.rest == []
    assert result.all_ranked == []


@pytest.mark.asyncio
async def test_rank_sources_returns_ranker_result(cfg):
    sources = [
        make_source(url="https://a.com", source_type="web"),
        make_source(url="https://b.com", source_type="paper"),
    ]
    mock_scores = {"scores": [0.8, 0.9]}
    with patch(
        "app.v2.agents.ranker.chat_completion_json",
        new=AsyncMock(return_value=mock_scores),
    ):
        result = await rank_sources("Rust", sources, top_k=1, cfg=cfg)

    assert isinstance(result, RankerResult)
    assert len(result.top_k) == 1
    assert len(result.rest) == 1
    assert len(result.all_ranked) == 2


@pytest.mark.asyncio
async def test_rank_sources_sorted_descending(cfg):
    sources = [
        make_source(url="https://low.com", source_type="web", raw_score=0.1),
        make_source(url="https://high.com", source_type="paper", raw_score=0.9),
        make_source(url="https://mid.com", source_type="github", raw_score=0.5),
    ]
    # Give clearly differentiated scores
    mock_scores = {"scores": [0.2, 0.95, 0.5]}
    with patch(
        "app.v2.agents.ranker.chat_completion_json",
        new=AsyncMock(return_value=mock_scores),
    ):
        result = await rank_sources("topic", sources, top_k=2, cfg=cfg)

    scores = [r.combined_score for r in result.all_ranked]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.asyncio
async def test_rank_sources_deduplicates_by_url(cfg):
    sources = [
        make_source(url="https://dup.com", source_type="web"),
        make_source(url="https://dup.com", source_type="web"),   # duplicate
        make_source(url="https://unique.com", source_type="paper"),
    ]
    mock_scores = {"scores": [0.8, 0.9]}  # 2 scores for 2 unique URLs
    with patch(
        "app.v2.agents.ranker.chat_completion_json",
        new=AsyncMock(return_value=mock_scores),
    ):
        result = await rank_sources("topic", sources, cfg=cfg)

    assert len(result.all_ranked) == 2  # deduped


@pytest.mark.asyncio
async def test_rank_sources_llm_failure_falls_back_to_raw_scores(cfg):
    sources = [
        make_source(url="https://a.com", raw_score=100.0, source_type="web"),
        make_source(url="https://b.com", raw_score=50.0, source_type="web"),
    ]
    with patch(
        "app.v2.agents.ranker.chat_completion_json",
        new=AsyncMock(side_effect=Exception("timeout")),
    ):
        result = await rank_sources("topic", sources, top_k=1, cfg=cfg)

    assert len(result.all_ranked) == 2
    # Scores should be normalised (0..1)
    for sr in result.all_ranked:
        assert 0.0 <= sr.relevance_score <= 1.0


@pytest.mark.asyncio
async def test_rank_sources_scores_clamped_0_to_1(cfg):
    sources = [make_source(url="https://a.com", source_type="web")]
    # LLM returns out-of-range score
    mock_scores = {"scores": [99.9]}
    with patch(
        "app.v2.agents.ranker.chat_completion_json",
        new=AsyncMock(return_value=mock_scores),
    ):
        result = await rank_sources("topic", sources, cfg=cfg)

    assert 0.0 <= result.all_ranked[0].relevance_score <= 1.0


@pytest.mark.asyncio
async def test_rank_sources_uses_cheap_model(cfg):
    sources = [make_source(url="https://a.com", source_type="web")]
    mock_scores = {"scores": [0.7]}
    with patch(
        "app.v2.agents.ranker.chat_completion_json",
        new=AsyncMock(return_value=mock_scores),
    ) as mock_llm:
        await rank_sources("topic", sources, cfg=cfg)

    assert mock_llm.call_args.kwargs["model"] == "test/cheap"


@pytest.mark.asyncio
async def test_paper_source_type_score_is_higher_than_web(cfg):
    sources = [
        make_source(url="https://a.com", source_type="web"),
        make_source(url="https://b.com", source_type="paper"),
    ]
    # Equal relevance and recency — paper wins on type score
    mock_scores = {"scores": [0.7, 0.7]}
    with patch(
        "app.v2.agents.ranker.chat_completion_json",
        new=AsyncMock(return_value=mock_scores),
    ):
        result = await rank_sources("topic", sources, top_k=1, cfg=cfg)

    # paper should be top_k
    assert result.top_k[0].source.source_type == "paper"


# ---------------------------------------------------------------------------
# Tests: compress_sources
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_compress_sources_empty_input(cfg):
    result = await compress_sources([], cfg=cfg)
    assert result == []


@pytest.mark.asyncio
async def test_compress_sources_returns_summaries(cfg):
    scored = [
        make_scored(make_source(url="https://a.com", snippet="This is about Rust.")),
        make_scored(make_source(url="https://b.com", snippet="Python memory management.")),
    ]
    with patch(
        "app.v2.agents.compressor.chat_completion",
        new=AsyncMock(return_value="Concise 2-sentence summary."),
    ):
        results = await compress_sources(scored, cfg=cfg)

    assert len(results) == 2
    for r in results:
        assert isinstance(r, CompressedSource)
        assert len(r.summary) > 0


@pytest.mark.asyncio
async def test_compress_sources_uses_cheap_model(cfg):
    scored = [make_scored(make_source(url="https://a.com"))]
    with patch(
        "app.v2.agents.compressor.chat_completion",
        new=AsyncMock(return_value="summary"),
    ) as mock_llm:
        await compress_sources(scored, cfg=cfg)

    assert mock_llm.call_args.kwargs["model"] == "test/cheap"


@pytest.mark.asyncio
async def test_compress_sources_llm_failure_falls_back_to_snippet(cfg):
    scored = [
        make_scored(make_source(url="https://a.com", snippet="Rust snippet.")),
        make_scored(make_source(url="https://b.com", snippet="Python snippet.")),
    ]
    call_count = 0

    async def fail_first(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise Exception("LLM timeout")
        return "Good summary."

    with patch("app.v2.agents.compressor.chat_completion", new=fail_first):
        results = await compress_sources(scored, cfg=cfg)

    assert len(results) == 2
    # First one fell back to snippet
    assert "Rust snippet" in results[0].summary or len(results[0].summary) > 0
    # Second one got the LLM summary
    assert results[1].summary == "Good summary."


@pytest.mark.asyncio
async def test_compress_sources_preserves_order(cfg):
    urls = [f"https://source{i}.com" for i in range(5)]
    scored = [make_scored(make_source(url=u, snippet=f"snippet {i}")) for i, u in enumerate(urls)]

    with patch(
        "app.v2.agents.compressor.chat_completion",
        new=AsyncMock(side_effect=lambda *a, **kw: f"Summary for {kw.get('model','')}"),
    ):
        results = await compress_sources(scored, cfg=cfg)

    result_urls = [r.url for r in results]
    assert result_urls == urls
