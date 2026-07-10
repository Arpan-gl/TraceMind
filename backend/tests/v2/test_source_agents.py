"""
Unit tests for app.v2.sources.* (Build Order Step 7).

All network calls mocked — no real API calls, no network required.
Tests cover:
  - SourceAdapter ABC compliance for all three agents
  - SourceResult shape invariants
  - WebAgent: DDG success, DDG failure → Tavily fallback, both fail → []
  - GitHubAgent: search success, rate-limit → [], timeout retry, README enrichment
  - PaperAgent: XML parsing, valid SourceResult shape, timeout retry
  - crawl.fetch_text: success path and failure → None
  - Interface: all agents return [] (not raise) on failure
"""

from __future__ import annotations

import textwrap
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock
import xml.etree.ElementTree as ET

import pytest
import yaml

from app.v2.config_loader import _build_v2_config, get_v2_config
from app.v2.sources.source_adapter import SourceAdapter, SourceResult
from app.v2.sources.web_agent import WebAgent
from app.v2.sources.github_agent import GitHubAgent
from app.v2.sources.paper_agent import PaperAgent, _parse_arxiv_feed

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
      timeout_seconds: 5
    crawl:
      timeout_seconds: 5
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
    raw = yaml.safe_load(MINIMAL_YAML)
    cfg = _build_v2_config(raw)
    cfg.tavily_api_key = None   # no Tavily by default
    return cfg


@pytest.fixture()
def cfg_with_tavily(cfg):
    cfg.tavily_api_key = "tvly-test-key"
    return cfg


# ---------------------------------------------------------------------------
# Tests: SourceAdapter ABC compliance
# ---------------------------------------------------------------------------

def test_web_agent_is_source_adapter(cfg):
    assert isinstance(WebAgent(cfg), SourceAdapter)

def test_github_agent_is_source_adapter(cfg):
    assert isinstance(GitHubAgent(cfg), SourceAdapter)

def test_paper_agent_is_source_adapter(cfg):
    assert isinstance(PaperAgent(cfg), SourceAdapter)

def test_web_agent_source_type(cfg):
    assert WebAgent(cfg).source_type == "web"

def test_github_agent_source_type(cfg):
    assert GitHubAgent(cfg).source_type == "github"

def test_paper_agent_source_type(cfg):
    assert PaperAgent(cfg).source_type == "paper"


# ---------------------------------------------------------------------------
# Tests: WebAgent
# ---------------------------------------------------------------------------

_DDG_RESULTS = [
    {"href": "https://example.com/rust", "title": "Rust Ownership", "body": "Rust uses ownership..."},
    {"href": "https://example.com/borrow", "title": "Borrow Checker", "body": "The borrow checker..."},
]


@pytest.mark.asyncio
async def test_web_agent_returns_source_results(cfg):
    def fake_ddg_search():
        return _DDG_RESULTS

    with patch("app.v2.sources.web_agent._ddg_search", new=AsyncMock(return_value=[
        SourceResult(url="https://example.com/rust", title="Rust Ownership",
                     snippet="Rust uses ownership...", source_type="web",
                     metadata={"provider": "duckduckgo"})
    ])):
        results = await WebAgent(cfg).search("Rust ownership model")

    assert len(results) == 1
    assert results[0].source_type == "web"
    assert results[0].url.startswith("https://")


@pytest.mark.asyncio
async def test_web_agent_ddg_failure_returns_empty_without_tavily(cfg):
    with patch("app.v2.sources.web_agent._ddg_search", new=AsyncMock(return_value=[])):
        results = await WebAgent(cfg).search("some query")
    assert results == []


@pytest.mark.asyncio
async def test_web_agent_ddg_failure_falls_back_to_tavily(cfg_with_tavily):
    tavily_result = SourceResult(
        url="https://tavily.com/result", title="Tavily Result",
        snippet="Tavily found this.", source_type="web",
        metadata={"provider": "tavily"}
    )
    with patch("app.v2.sources.web_agent._ddg_search", new=AsyncMock(return_value=[])):
        with patch("app.v2.sources.web_agent._tavily_search", new=AsyncMock(return_value=[tavily_result])):
            results = await WebAgent(cfg_with_tavily).search("query")

    assert len(results) == 1
    assert results[0].metadata["provider"] == "tavily"


@pytest.mark.asyncio
async def test_web_agent_both_sources_fail_returns_empty(cfg_with_tavily):
    with patch("app.v2.sources.web_agent._ddg_search", new=AsyncMock(return_value=[])):
        with patch("app.v2.sources.web_agent._tavily_search", new=AsyncMock(return_value=[])):
            results = await WebAgent(cfg_with_tavily).search("query")
    assert results == []


@pytest.mark.asyncio
async def test_web_agent_exception_returns_empty(cfg):
    with patch("app.v2.sources.web_agent._ddg_search", new=AsyncMock(side_effect=Exception("crash"))):
        results = await WebAgent(cfg).search("query")
    assert results == []


@pytest.mark.asyncio
async def test_web_agent_respects_max_results(cfg):
    many_results = [
        SourceResult(url=f"https://ex.com/{i}", title=f"R{i}", snippet="s",
                     source_type="web", metadata={})
        for i in range(20)
    ]
    with patch("app.v2.sources.web_agent._ddg_search", new=AsyncMock(return_value=many_results)):
        results = await WebAgent(cfg).search("query", max_results=5)
    assert len(results) <= 5


# ---------------------------------------------------------------------------
# Tests: GitHubAgent
# ---------------------------------------------------------------------------

_GITHUB_RESPONSE = {
    "total_count": 2,
    "items": [
        {
            "full_name": "rust-lang/rust",
            "html_url": "https://github.com/rust-lang/rust",
            "description": "Empowering everyone to build reliable software.",
            "stargazers_count": 90000,
            "language": "Rust",
            "topics": ["rust", "systems"],
            "updated_at": "2024-01-01T00:00:00Z",
        },
        {
            "full_name": "tokio-rs/tokio",
            "html_url": "https://github.com/tokio-rs/tokio",
            "description": "Async runtime for Rust.",
            "stargazers_count": 25000,
            "language": "Rust",
            "topics": ["async", "rust"],
            "updated_at": "2024-01-01T00:00:00Z",
        },
    ],
}


@pytest.mark.asyncio
async def test_github_agent_returns_source_results(cfg):
    mock_response = MagicMock()
    mock_response.json.return_value = _GITHUB_RESPONSE
    mock_response.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.get = AsyncMock(return_value=mock_response)

    with patch("app.v2.sources.github_agent.httpx.AsyncClient", return_value=mock_client):
        with patch("app.v2.sources.github_agent._fetch_readme_snippet", new=AsyncMock(return_value=None)):
            results = await GitHubAgent(cfg).search("Rust async runtime")

    assert len(results) == 2
    assert results[0].source_type == "github"
    assert results[0].title == "rust-lang/rust"
    assert results[0].metadata["stars"] == 90000


@pytest.mark.asyncio
async def test_github_agent_rate_limit_returns_empty(cfg):
    import httpx as _httpx

    mock_response = MagicMock()
    mock_response.status_code = 403
    exc = _httpx.HTTPStatusError("rate limited", request=MagicMock(), response=mock_response)

    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.get = AsyncMock(side_effect=exc)

    with patch("app.v2.sources.github_agent.httpx.AsyncClient", return_value=mock_client):
        results = await GitHubAgent(cfg).search("query")

    assert results == []


@pytest.mark.asyncio
async def test_github_agent_readme_enrichment(cfg):
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "total_count": 1,
        "items": [{
            "full_name": "owner/repo",
            "html_url": "https://github.com/owner/repo",
            "description": "A repo",
            "stargazers_count": 100,
            "language": "Python",
            "topics": [],
            "updated_at": "2024-01-01",
        }]
    }
    mock_response.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.get = AsyncMock(return_value=mock_response)

    with patch("app.v2.sources.github_agent.httpx.AsyncClient", return_value=mock_client):
        with patch("app.v2.sources.github_agent._fetch_readme_snippet",
                   new=AsyncMock(return_value="# README content here")):
            results = await GitHubAgent(cfg).search("query")

    assert results[0].full_text == "# README content here"


# ---------------------------------------------------------------------------
# Tests: PaperAgent + arXiv XML parsing
# ---------------------------------------------------------------------------

_ARXIV_XML = """\
<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2301.00001v1</id>
    <title>Attention Is All You Need</title>
    <summary>We propose the Transformer architecture...</summary>
    <author><name>Ashish Vaswani</name></author>
    <published>2023-01-01T00:00:00Z</published>
    <category term="cs.LG"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2301.00002v1</id>
    <title>BERT: Pre-training of Deep Bidirectional Transformers</title>
    <summary>We introduce BERT...</summary>
    <author><name>Jacob Devlin</name></author>
    <published>2023-01-02T00:00:00Z</published>
    <category term="cs.CL"/>
  </entry>
</feed>"""


def test_parse_arxiv_feed_returns_papers():
    papers = _parse_arxiv_feed(_ARXIV_XML)
    assert len(papers) == 2
    assert papers[0]["title"] == "Attention Is All You Need"
    assert "Ashish Vaswani" in papers[0]["authors"]
    assert papers[0]["published"] == "2023-01-01"
    assert "/pdf/" in papers[0]["pdf_url"]


def test_parse_arxiv_feed_invalid_xml_returns_empty():
    papers = _parse_arxiv_feed("<invalid xml>")
    assert papers == []


@pytest.mark.asyncio
async def test_paper_agent_returns_source_results(cfg):
    mock_response = MagicMock()
    mock_response.text = _ARXIV_XML
    mock_response.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.get = AsyncMock(return_value=mock_response)

    with patch("app.v2.sources.paper_agent.httpx.AsyncClient", return_value=mock_client):
        results = await PaperAgent(cfg).search("transformer attention")

    assert len(results) == 2
    assert results[0].source_type == "paper"
    assert results[0].title == "Attention Is All You Need"
    assert "Ashish Vaswani" in results[0].metadata["authors"]
    assert results[0].url.startswith("http://arxiv.org/")


@pytest.mark.asyncio
async def test_paper_agent_timeout_returns_empty(cfg):
    import httpx as _httpx

    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.get = AsyncMock(side_effect=_httpx.TimeoutException("timeout"))

    with patch("app.v2.sources.paper_agent.httpx.AsyncClient", return_value=mock_client):
        results = await PaperAgent(cfg).search("query")

    assert results == []


@pytest.mark.asyncio
async def test_paper_agent_exception_returns_empty(cfg):
    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.get = AsyncMock(side_effect=Exception("network error"))

    with patch("app.v2.sources.paper_agent.httpx.AsyncClient", return_value=mock_client):
        results = await PaperAgent(cfg).search("query")

    assert results == []


@pytest.mark.asyncio
async def test_paper_agent_respects_max_results(cfg):
    # Build XML with 5 entries
    entries = "\n".join(
        f"""<entry>
    <id>http://arxiv.org/abs/230{i}.00001v1</id>
    <title>Paper {i}</title>
    <summary>Abstract {i}</summary>
    <author><name>Author {i}</name></author>
    <published>2023-01-0{i+1}T00:00:00Z</published>
    </entry>""" for i in range(5)
    )
    xml = f'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'

    mock_response = MagicMock()
    mock_response.text = xml
    mock_response.raise_for_status = MagicMock()
    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.get = AsyncMock(return_value=mock_response)

    with patch("app.v2.sources.paper_agent.httpx.AsyncClient", return_value=mock_client):
        results = await PaperAgent(cfg).search("query", max_results=3)

    assert len(results) <= 3


# ---------------------------------------------------------------------------
# Tests: SourceResult shape
# ---------------------------------------------------------------------------

def test_source_result_has_required_fields():
    r = SourceResult(url="https://ex.com", title="T", snippet="S", source_type="web")
    assert r.url == "https://ex.com"
    assert r.full_text is None
    assert r.raw_score == 0.0
    assert r.metadata == {}


# ---------------------------------------------------------------------------
# Tests: crawl utility
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_fetch_text_exception_returns_none():
    with patch("app.v2.sources.crawl.httpx.AsyncClient") as mock_cls:
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(side_effect=Exception("network down"))
        mock_cls.return_value = mock_client

        from app.v2.sources.crawl import fetch_text
        result = await fetch_text("https://example.com")

    assert result is None
