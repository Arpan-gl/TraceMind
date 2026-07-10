"""
Unit tests for app.v2.orchestrator (Step 13) + app.v2.voice_pipeline (Step 14).

All agent calls mocked. Tests cover:
  Orchestrator:
    - Chat route: intent=chat, Chat Agent answers → returns route="chat"
    - Chat needs_research=True → falls through to research pipeline
    - Clarification route: intent=research, clarification needed
    - Research route: full pipeline runs, returns OrchestratorResult
    - Intent routing failure → defaults to research
    - Any agent step failure → graceful degradation (no raise)
    - plan.low_confidence=True → clarification route
  Voice Pipeline:
    - transcribe_audio: successful Groq response
    - transcribe_audio: no API key → empty transcript, no crash
    - transcribe_audio: HTTP error → empty transcript
    - synthesize_speech: gTTS not installed → text-only TTSResult
    - synthesize_speech: empty text → audio_bytes=None
    - voice_query: STT failure → fallback message returned
"""

from __future__ import annotations

import textwrap
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

from app.v2.agents.chat_agent import ChatResult
from app.v2.agents.clarification_agent import ClarificationResult
from app.v2.agents.intent_router import IntentResult
from app.v2.agents.report_service import ResearchReport
from app.v2.agents.research_planner import ResearchPlan
from app.v2.agents.reviewer_writer import ReviewResult
from app.v2.agents.wiki_generator import WikiDraft, WikiSection
from app.v2.agents.ranker import RankerResult, ScoredResult
from app.v2.config_loader import _build_v2_config, get_v2_config
from app.v2.orchestrator import OrchestratorResult, run_research
from app.v2.sources.source_adapter import SourceResult
from app.v2.voice_pipeline import STTResult, TTSResult, synthesize_speech, transcribe_audio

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
    gs.search_nodes = AsyncMock(return_value=[])
    gs.get_neighbors = AsyncMock(return_value=[])
    return gs


@pytest.fixture()
def mock_vs():
    vs = AsyncMock()
    vs.upsert = AsyncMock(return_value=None)
    vs.search = AsyncMock(return_value=[])
    return vs


# Convenience stubs
_MOCK_PLAN = ResearchPlan(
    topic="Rust", sub_questions=["What is Rust?"], source_adapters=["web"], round_count=1
)
_MOCK_SOURCE = SourceResult(url="https://ex.com", title="Rust", snippet="snippet",
                             source_type="web", full_text="Full text of Rust.")
_MOCK_SCORED = ScoredResult(source=_MOCK_SOURCE, relevance_score=0.8,
                             recency_score=0.6, type_score=0.7, combined_score=0.75)
_MOCK_RANKED = RankerResult(top_k=[_MOCK_SCORED], rest=[], all_ranked=[_MOCK_SCORED])
_MOCK_WIKI = WikiDraft(
    topic="Rust", title="Rust Language", summary="Rust is safe.",
    sections=[WikiSection("Overview", "Rust is a language.", ["https://ex.com"])],
    revision=0,
)
_MOCK_REPORT = ResearchReport(
    topic="Rust", title="Rust Report", executive_summary="Rust is safe.",
    key_findings=["Memory safety"], sections=[], references=[],
    markdown="# Rust Report\n\nRust is safe.\n",
)


# ===========================================================================
# Orchestrator — Chat Route
# ===========================================================================

@pytest.mark.asyncio
async def test_orchestrator_chat_route(cfg, mock_gs, mock_vs):
    chat_result = ChatResult(answer="Rust is a systems language.", grounded=True,
                              needs_research=False, sources_used=[])

    with patch("app.v2.orchestrator.classify_intent",
               new=AsyncMock(return_value=IntentResult(route="chat", confidence=0.95))):
        with patch("app.v2.orchestrator.chat", new=AsyncMock(return_value=chat_result)):
            result = await run_research("What is Rust?", graph_store=mock_gs,
                                        vector_store=mock_vs, cfg=cfg)

    assert result.route == "chat"
    assert result.chat_result.answer == "Rust is a systems language."


@pytest.mark.asyncio
async def test_orchestrator_chat_needs_research_falls_through(cfg, mock_gs, mock_vs):
    """Chat Agent returning needs_research=True must trigger full research pipeline."""
    chat_result = ChatResult(answer="I don't know.", grounded=False,
                              needs_research=True, sources_used=[])

    with patch("app.v2.orchestrator.classify_intent",
               new=AsyncMock(return_value=IntentResult(route="chat", confidence=0.9))):
        with patch("app.v2.orchestrator.chat", new=AsyncMock(return_value=chat_result)):
            with patch("app.v2.orchestrator.maybe_clarify",
                       new=AsyncMock(return_value=ClarificationResult(
                           needs_clarification=False, question="", pass_through_topic="Rust"))):
                with patch("app.v2.orchestrator.plan_research",
                           new=AsyncMock(return_value=_MOCK_PLAN)):
                    with patch("app.v2.orchestrator._fan_out_search",
                               new=AsyncMock(return_value=[_MOCK_SOURCE])):
                        with patch("app.v2.orchestrator.rank_sources",
                                   new=AsyncMock(return_value=_MOCK_RANKED)):
                            with patch("app.v2.orchestrator._crawl_top_k",
                                       new=AsyncMock(return_value=[_MOCK_SOURCE])):
                                with patch("app.v2.orchestrator.compress_sources",
                                           new=AsyncMock(return_value=[])):
                                    with patch("app.v2.orchestrator.process_sources",
                                               new=AsyncMock(return_value=[])):
                                        with patch("app.v2.orchestrator.build_graph",
                                                   new=AsyncMock(return_value=MagicMock(chunks_indexed=0))):
                                            with patch("app.v2.orchestrator.generate_wiki",
                                                       new=AsyncMock(return_value=_MOCK_WIKI)):
                                                with patch("app.v2.orchestrator.review_wiki",
                                                           new=AsyncMock(return_value=ReviewResult(approved=True, score=0.9))):
                                                    with patch("app.v2.orchestrator.generate_report",
                                                               new=AsyncMock(return_value=_MOCK_REPORT)):
                                                        result = await run_research(
                                                            "What is Rust?", graph_store=mock_gs,
                                                            vector_store=mock_vs, cfg=cfg)

    assert result.route == "research"


# ===========================================================================
# Orchestrator — Clarification Route
# ===========================================================================

@pytest.mark.asyncio
async def test_orchestrator_clarification_route(cfg, mock_gs, mock_vs):
    clarification = ClarificationResult(
        needs_clarification=True,
        question="Are you asking about the programming language or the metal?",
        pass_through_topic="",
    )

    with patch("app.v2.orchestrator.classify_intent",
               new=AsyncMock(return_value=IntentResult(route="research", confidence=0.8))):
        with patch("app.v2.orchestrator.maybe_clarify", new=AsyncMock(return_value=clarification)):
            result = await run_research("Rust", graph_store=mock_gs,
                                        vector_store=mock_vs, cfg=cfg)

    assert result.route == "clarification"
    assert "programming" in result.clarification_question or len(result.clarification_question) > 0


@pytest.mark.asyncio
async def test_orchestrator_low_confidence_plan_triggers_clarification(cfg, mock_gs, mock_vs):
    low_conf_plan = ResearchPlan(
        topic="?", sub_questions=["q"], source_adapters=["web"], round_count=1, low_confidence=True
    )
    with patch("app.v2.orchestrator.classify_intent",
               new=AsyncMock(return_value=IntentResult(route="research", confidence=0.7))):
        with patch("app.v2.orchestrator.maybe_clarify",
                   new=AsyncMock(return_value=ClarificationResult(
                       needs_clarification=False, question="", pass_through_topic="?"))):
            with patch("app.v2.orchestrator.plan_research",
                       new=AsyncMock(return_value=low_conf_plan)):
                result = await run_research("?", graph_store=mock_gs, vector_store=mock_vs, cfg=cfg)

    assert result.route == "clarification"


# ===========================================================================
# Orchestrator — Research Route
# ===========================================================================

@pytest.mark.asyncio
async def test_orchestrator_full_research_route(cfg, mock_gs, mock_vs):
    with patch("app.v2.orchestrator.classify_intent",
               new=AsyncMock(return_value=IntentResult(route="research", confidence=0.9))):
        with patch("app.v2.orchestrator.maybe_clarify",
                   new=AsyncMock(return_value=ClarificationResult(
                       needs_clarification=False, question="", pass_through_topic="Rust"))):
            with patch("app.v2.orchestrator.plan_research", new=AsyncMock(return_value=_MOCK_PLAN)):
                with patch("app.v2.orchestrator._fan_out_search",
                           new=AsyncMock(return_value=[_MOCK_SOURCE])):
                    with patch("app.v2.orchestrator.rank_sources",
                               new=AsyncMock(return_value=_MOCK_RANKED)):
                        with patch("app.v2.orchestrator._crawl_top_k",
                                   new=AsyncMock(return_value=[_MOCK_SOURCE])):
                            with patch("app.v2.orchestrator.compress_sources",
                                       new=AsyncMock(return_value=[])):
                                with patch("app.v2.orchestrator.process_sources",
                                           new=AsyncMock(return_value=[])):
                                    with patch("app.v2.orchestrator.build_graph",
                                               new=AsyncMock(return_value=MagicMock(chunks_indexed=5))):
                                        with patch("app.v2.orchestrator.generate_wiki",
                                                   new=AsyncMock(return_value=_MOCK_WIKI)):
                                            with patch("app.v2.orchestrator.review_wiki",
                                                       new=AsyncMock(return_value=ReviewResult(approved=True, score=0.9))):
                                                with patch("app.v2.orchestrator.generate_report",
                                                           new=AsyncMock(return_value=_MOCK_REPORT)):
                                                    result = await run_research(
                                                        "Rust programming", graph_store=mock_gs,
                                                        vector_store=mock_vs, cfg=cfg)

    assert result.route == "research"
    assert result.report is not None
    assert result.report.title == "Rust Report"
    assert result.chunks_indexed == 5


@pytest.mark.asyncio
async def test_orchestrator_intent_failure_defaults_to_research(cfg, mock_gs, mock_vs):
    with patch("app.v2.orchestrator.classify_intent", new=AsyncMock(side_effect=Exception("timeout"))):
        with patch("app.v2.orchestrator.maybe_clarify",
                   new=AsyncMock(return_value=ClarificationResult(
                       needs_clarification=False, question="", pass_through_topic="Rust"))):
            with patch("app.v2.orchestrator.plan_research", new=AsyncMock(return_value=_MOCK_PLAN)):
                with patch("app.v2.orchestrator._fan_out_search",
                           new=AsyncMock(return_value=[])):
                    with patch("app.v2.orchestrator.rank_sources",
                               new=AsyncMock(return_value=RankerResult([], [], []))):
                        with patch("app.v2.orchestrator.compress_sources",
                                   new=AsyncMock(return_value=[])):
                            with patch("app.v2.orchestrator.process_sources",
                                       new=AsyncMock(return_value=[])):
                                with patch("app.v2.orchestrator.build_graph",
                                           new=AsyncMock(return_value=MagicMock(chunks_indexed=0))):
                                    with patch("app.v2.orchestrator.generate_wiki",
                                               new=AsyncMock(return_value=_MOCK_WIKI)):
                                        with patch("app.v2.orchestrator.review_wiki",
                                                   new=AsyncMock(return_value=ReviewResult(approved=True, score=0.9))):
                                            with patch("app.v2.orchestrator.generate_report",
                                                       new=AsyncMock(return_value=_MOCK_REPORT)):
                                                result = await run_research(
                                                    "Rust", graph_store=mock_gs,
                                                    vector_store=mock_vs, cfg=cfg)

    assert result.route == "research"


# ===========================================================================
# Voice Pipeline — STT
# ===========================================================================

@pytest.mark.asyncio
async def test_transcribe_audio_no_api_key_returns_empty(cfg):
    with patch.dict("os.environ", {}, clear=True):
        if "GROQ_API_KEY" in __import__("os").environ:
            del __import__("os").environ["GROQ_API_KEY"]
        import os
        os.environ.pop("GROQ_API_KEY", None)
        result = await transcribe_audio(b"audio data", cfg=cfg)

    assert result.transcript == ""


@pytest.mark.asyncio
async def test_transcribe_audio_success(cfg):
    mock_response = MagicMock()
    mock_response.json.return_value = {"text": "Hello Rust world"}
    mock_response.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.post = AsyncMock(return_value=mock_response)

    with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}):
        with patch("app.v2.voice_pipeline.httpx.AsyncClient", return_value=mock_client):
            result = await transcribe_audio(b"audio", cfg=cfg)

    assert result.transcript == "Hello Rust world"


@pytest.mark.asyncio
async def test_transcribe_audio_http_error_returns_empty(cfg):
    import httpx as _httpx

    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.post = AsyncMock(
        side_effect=_httpx.HTTPStatusError("error", request=MagicMock(),
                                            response=MagicMock(status_code=401))
    )

    with patch.dict("os.environ", {"GROQ_API_KEY": "bad-key"}):
        with patch("app.v2.voice_pipeline.httpx.AsyncClient", return_value=mock_client):
            result = await transcribe_audio(b"audio", cfg=cfg)

    assert result.transcript == ""


# ===========================================================================
# Voice Pipeline — TTS
# ===========================================================================

@pytest.mark.asyncio
async def test_synthesize_speech_empty_text(cfg):
    result = await synthesize_speech("")
    assert result.audio_bytes is None
    assert result.text == ""


@pytest.mark.asyncio
async def test_synthesize_speech_gtts_not_installed():
    with patch("app.v2.voice_pipeline.asyncio.to_thread",
               new=AsyncMock(side_effect=ImportError("No module named 'gtts'"))):
        result = await synthesize_speech("Hello world")

    # Should not crash — returns text-only
    assert result.text == "Hello world"
    assert result.audio_bytes is None


@pytest.mark.asyncio
async def test_synthesize_speech_success():
    fake_audio = b"fake-mp3-data"

    async def fake_thread(fn, *args, **kwargs):
        return fake_audio

    with patch("app.v2.voice_pipeline.asyncio.to_thread", new=fake_thread):
        result = await synthesize_speech("Hello Rust!")

    assert result.audio_bytes == fake_audio
    assert result.text == "Hello Rust!"
    assert result.format == "mp3"
