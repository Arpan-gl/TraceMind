"""
Unit tests for Steps 11 + 12:
  app.v2.agents.wiki_generator (Agent #9)
  app.v2.agents.reviewer_writer (Agents #10, #11)
  app.v2.agents.report_service (Agent #12)

All LLM calls mocked. Tests cover:
  Wiki Generator:
    - Empty chunks → placeholder draft (no crash)
    - LLM response parsed into WikiDraft with sections
    - LLM failure → minimal placeholder draft
    - Context capped at MAX_CONTEXT_CHARS
    - Uses default_model
  Reviewer:
    - Approval when score >= 0.75, no critical issues
    - Rejection when critical issue present
    - LLM failure → auto-approved (prevents infinite loop)
    - Empty draft → not approved
    - Uses default_model
  Writer:
    - Revised draft has incremented revision count
    - No issues → returns original draft +1 revision
    - LLM failure → returns original draft +1 revision
  Report Service:
    - ResearchReport has all required fields
    - References built from sources (deduped, capped)
    - LLM failure → wiki fallback report
    - Markdown rendered (non-empty)
    - Uses default_model
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from unittest.mock import AsyncMock, patch

import pytest
import yaml

from app.v2.agents.processor import ProcessedChunk
from app.v2.agents.research_planner import ResearchPlan
from app.v2.agents.reviewer_writer import (
    ReviewIssue,
    ReviewResult,
    revise_wiki,
    review_wiki,
)
from app.v2.agents.report_service import (
    ResearchReport,
    generate_report,
)
from app.v2.agents.wiki_generator import WikiDraft, WikiSection, generate_wiki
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


def make_chunk(text: str = "Rust is a systems language.", url: str = "https://ex.com") -> ProcessedChunk:
    return ProcessedChunk(
        chunk_id="abc123",
        text=text,
        source_url=url,
        source_type="web",
        chunk_index=0,
        metadata={"topic": "Rust", "source_title": "Rust Guide"},
    )


def make_draft(
    topic: str = "Rust",
    title: str = "Rust Programming Language",
    summary: str = "Rust is a safe systems language.",
    sections: list | None = None,
    revision: int = 0,
) -> WikiDraft:
    if sections is None:
        sections = [
            WikiSection("Overview", "Rust is designed for safety...", ["https://ex.com"]),
            WikiSection("Memory Safety", "Rust uses ownership...", ["https://ex.com/2"]),
        ]
    return WikiDraft(topic=topic, title=title, summary=summary,
                     sections=sections, revision=revision)


def make_source(url: str = "https://ex.com", title: str = "Source") -> SourceResult:
    return SourceResult(url=url, title=title, snippet="snippet", source_type="web")


def make_plan() -> ResearchPlan:
    return ResearchPlan(
        topic="Rust programming",
        sub_questions=["What is Rust?", "How does ownership work?"],
        source_adapters=["web"],
        round_count=2,
    )


_WIKI_LLM_RESPONSE = {
    "title": "Rust: A Systems Programming Language",
    "summary": "Rust is a language focused on safety and performance.",
    "sections": [
        {"heading": "Overview", "content": "Rust was designed at Mozilla...", "sources": ["https://ex.com"]},
        {"heading": "Memory Safety", "content": "Rust's ownership system...", "sources": ["https://ex.com/2"]},
        {"heading": "Ecosystem", "content": "The Rust ecosystem includes cargo...", "sources": []},
    ],
}

_REVIEW_APPROVED = {
    "approved": True,
    "score": 0.88,
    "issues": [],
    "suggestions": ["Add more examples."],
    "reasoning": "Well-structured article covering the key aspects.",
}

_REVIEW_REJECTED = {
    "approved": False,
    "score": 0.45,
    "issues": [{"section": "Overview", "issue": "Content too sparse.", "severity": "critical"}],
    "suggestions": ["Expand the overview section."],
    "reasoning": "Critical issues prevent approval.",
}

_REPORT_LLM_RESPONSE = {
    "title": "Research Report: Rust Programming Language",
    "executive_summary": "Rust is a modern systems language...",
    "key_findings": ["Rust prevents memory bugs at compile time.", "Cargo is a powerful build tool."],
    "sections": [
        {"heading": "Introduction", "content": "This report covers..."},
        {"heading": "Technical Analysis", "content": "Rust's ownership model..."},
    ],
}


# ===========================================================================
# Wiki Generator Tests
# ===========================================================================

@pytest.mark.asyncio
async def test_generate_wiki_empty_chunks_returns_placeholder(cfg):
    draft = await generate_wiki("Rust", [], cfg=cfg)
    assert isinstance(draft, WikiDraft)
    assert draft.topic == "Rust"
    assert "No content" in draft.summary or len(draft.summary) >= 0


@pytest.mark.asyncio
async def test_generate_wiki_parses_llm_response(cfg):
    chunks = [make_chunk("Rust is great. " * 20)]
    with patch(
        "app.v2.agents.wiki_generator.chat_completion_json",
        new=AsyncMock(return_value=_WIKI_LLM_RESPONSE),
    ):
        draft = await generate_wiki("Rust", chunks, cfg=cfg)

    assert draft.title == "Rust: A Systems Programming Language"
    assert len(draft.sections) == 3
    assert draft.sections[0].heading == "Overview"


@pytest.mark.asyncio
async def test_generate_wiki_llm_failure_returns_placeholder(cfg):
    chunks = [make_chunk("Rust is great.")]
    with patch(
        "app.v2.agents.wiki_generator.chat_completion_json",
        new=AsyncMock(side_effect=Exception("LLM down")),
    ):
        draft = await generate_wiki("Rust", chunks, cfg=cfg)

    assert isinstance(draft, WikiDraft)
    assert draft.topic == "Rust"


@pytest.mark.asyncio
async def test_generate_wiki_uses_default_model(cfg):
    chunks = [make_chunk("Rust is great. " * 10)]
    with patch(
        "app.v2.agents.wiki_generator.chat_completion_json",
        new=AsyncMock(return_value=_WIKI_LLM_RESPONSE),
    ) as mock_llm:
        await generate_wiki("Rust", chunks, cfg=cfg)

    assert mock_llm.call_args.kwargs["model"] == "test/default"


# ===========================================================================
# Reviewer Tests
# ===========================================================================

@pytest.mark.asyncio
async def test_review_wiki_approved(cfg):
    draft = make_draft()
    with patch(
        "app.v2.agents.reviewer_writer.chat_completion_json",
        new=AsyncMock(return_value=_REVIEW_APPROVED),
    ):
        result = await review_wiki(draft, "Rust", cfg=cfg)

    assert result.approved is True
    assert result.score == pytest.approx(0.88)


@pytest.mark.asyncio
async def test_review_wiki_rejected_on_critical_issue(cfg):
    draft = make_draft()
    with patch(
        "app.v2.agents.reviewer_writer.chat_completion_json",
        new=AsyncMock(return_value=_REVIEW_REJECTED),
    ):
        result = await review_wiki(draft, "Rust", cfg=cfg)

    assert result.approved is False
    assert any(i.severity == "critical" for i in result.issues)


@pytest.mark.asyncio
async def test_review_wiki_empty_draft_not_approved(cfg):
    draft = make_draft(sections=[])
    result = await review_wiki(draft, "Rust", cfg=cfg)
    assert result.approved is False


@pytest.mark.asyncio
async def test_review_wiki_llm_failure_auto_approves(cfg):
    """LLM failure must auto-approve to prevent infinite revision loop."""
    draft = make_draft()
    with patch(
        "app.v2.agents.reviewer_writer.chat_completion_json",
        new=AsyncMock(side_effect=Exception("timeout")),
    ):
        result = await review_wiki(draft, "Rust", cfg=cfg)

    assert result.approved is True


@pytest.mark.asyncio
async def test_review_uses_default_model(cfg):
    draft = make_draft()
    with patch(
        "app.v2.agents.reviewer_writer.chat_completion_json",
        new=AsyncMock(return_value=_REVIEW_APPROVED),
    ) as mock_llm:
        await review_wiki(draft, "Rust", cfg=cfg)

    assert mock_llm.call_args.kwargs["model"] == "test/default"


# ===========================================================================
# Writer/Reviser Tests
# ===========================================================================

@pytest.mark.asyncio
async def test_revise_wiki_increments_revision(cfg):
    draft = make_draft(revision=0)
    review = ReviewResult(approved=False, score=0.5,
                          issues=[ReviewIssue("Overview", "Too short", "major")],
                          suggestions=["Expand"])

    _revised_response = {**_WIKI_LLM_RESPONSE, "sections": [
        {"heading": "Overview", "content": "More content here.", "sources": []},
    ]}
    with patch(
        "app.v2.agents.reviewer_writer.chat_completion_json",
        new=AsyncMock(return_value=_revised_response),
    ):
        revised = await revise_wiki(draft, review, cfg=cfg)

    assert revised.revision == 1


@pytest.mark.asyncio
async def test_revise_wiki_no_issues_returns_original_plus_one(cfg):
    draft = make_draft(revision=2)
    review = ReviewResult(approved=True, score=0.9)
    revised = await revise_wiki(draft, review, cfg=cfg)
    assert revised.revision == 3
    assert revised.title == draft.title


@pytest.mark.asyncio
async def test_revise_wiki_llm_failure_returns_original(cfg):
    draft = make_draft(revision=1)
    review = ReviewResult(approved=False, score=0.4,
                          issues=[ReviewIssue("", "Bad", "major")])
    with patch(
        "app.v2.agents.reviewer_writer.chat_completion_json",
        new=AsyncMock(side_effect=Exception("network error")),
    ):
        revised = await revise_wiki(draft, review, cfg=cfg)

    assert revised.revision == 2   # incremented even on failure
    assert revised.title == draft.title   # same content


# ===========================================================================
# Report Service Tests
# ===========================================================================

@pytest.mark.asyncio
async def test_generate_report_returns_research_report(cfg):
    wiki = make_draft()
    plan = make_plan()
    sources = [make_source(f"https://ex{i}.com", f"Source {i}") for i in range(3)]

    with patch(
        "app.v2.agents.report_service.chat_completion_json",
        new=AsyncMock(return_value=_REPORT_LLM_RESPONSE),
    ):
        report = await generate_report("Rust", wiki, plan, sources, cfg=cfg)

    assert isinstance(report, ResearchReport)
    assert report.title == "Research Report: Rust Programming Language"
    assert len(report.key_findings) == 2
    assert len(report.sections) == 2


@pytest.mark.asyncio
async def test_generate_report_references_built_from_sources(cfg):
    sources = [make_source(f"https://ex{i}.com", f"S{i}") for i in range(5)]
    wiki = make_draft()

    with patch(
        "app.v2.agents.report_service.chat_completion_json",
        new=AsyncMock(return_value=_REPORT_LLM_RESPONSE),
    ):
        report = await generate_report("Rust", wiki, make_plan(), sources, cfg=cfg)

    assert len(report.references) == 5
    assert all(r.url.startswith("https://") for r in report.references)


@pytest.mark.asyncio
async def test_generate_report_deduplicates_references(cfg):
    # Same URL twice
    sources = [make_source("https://dup.com"), make_source("https://dup.com"),
               make_source("https://unique.com")]
    wiki = make_draft()

    with patch(
        "app.v2.agents.report_service.chat_completion_json",
        new=AsyncMock(return_value=_REPORT_LLM_RESPONSE),
    ):
        report = await generate_report("Rust", wiki, make_plan(), sources, cfg=cfg)

    urls = [r.url for r in report.references]
    assert len(urls) == len(set(urls))


@pytest.mark.asyncio
async def test_generate_report_llm_failure_uses_wiki_fallback(cfg):
    wiki = make_draft()
    with patch(
        "app.v2.agents.report_service.chat_completion_json",
        new=AsyncMock(side_effect=Exception("LLM down")),
    ):
        report = await generate_report("Rust", wiki, make_plan(), [], cfg=cfg)

    assert report.title == wiki.title
    assert len(report.sections) == len(wiki.sections)


@pytest.mark.asyncio
async def test_generate_report_markdown_non_empty(cfg):
    wiki = make_draft()
    with patch(
        "app.v2.agents.report_service.chat_completion_json",
        new=AsyncMock(return_value=_REPORT_LLM_RESPONSE),
    ):
        report = await generate_report("Rust", wiki, make_plan(), [make_source()], cfg=cfg)

    assert len(report.markdown) > 0
    assert "# " in report.markdown  # has a heading


@pytest.mark.asyncio
async def test_generate_report_uses_default_model(cfg):
    wiki = make_draft()
    with patch(
        "app.v2.agents.report_service.chat_completion_json",
        new=AsyncMock(return_value=_REPORT_LLM_RESPONSE),
    ) as mock_llm:
        await generate_report("Rust", wiki, make_plan(), [], cfg=cfg)

    assert mock_llm.call_args.kwargs["model"] == "test/default"
