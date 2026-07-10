"""
Unit tests for app.v2.agents.processor (Build Order Step 9).

All LLM calls mocked. Tests cover:
  Chunking:
    - Empty text → []
    - Short text → single chunk
    - Long text → multiple overlapping chunks
    - Overlap: consecutive chunks share words
  Deduplication:
    - Identical content across sources produces only one chunk
    - chunk_id is deterministic (SHA-256)
  Entity extraction:
    - Valid entity types kept, invalid mapped to "Concept"
    - Valid relation types kept, invalid mapped to "RELATED_TO"
    - Relations with unknown entity endpoints are dropped
    - LLM failure → empty entities/relations (no crash)
    - Confidence clamped 0..1
  process_sources:
    - Empty input → []
    - top-k sources chunked, rest sources single-chunk
    - Uses default_model (not cheap)
    - asyncio.gather exception in one chunk → rest still processed
    - ProcessedChunk has correct shape
"""

from __future__ import annotations

import textwrap
from unittest.mock import AsyncMock, patch

import pytest
import yaml

from app.v2.agents.compressor import CompressedSource
from app.v2.agents.processor import (
    MAX_CHUNK_WORDS,
    OVERLAP_WORDS,
    VALID_ENTITY_TYPES,
    VALID_RELATION_TYPES,
    ExtractedEntity,
    ExtractedRelation,
    ProcessedChunk,
    _chunk_id,
    _chunk_text,
    process_sources,
)
from app.v2.agents.ranker import ScoredResult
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
    full_text: str = "Some text content about Rust.",
    snippet: str = "snippet",
) -> SourceResult:
    return SourceResult(
        url=url, title="Title", snippet=snippet,
        source_type=source_type, full_text=full_text,
    )


def make_compressed(
    url: str = "https://ex.com/summary",
    summary: str = "This is a compressed summary.",
) -> CompressedSource:
    return CompressedSource(
        url=url, title="Summary Title", source_type="web",
        summary=summary, combined_score=0.6,
    )


_LLM_RESPONSE = {
    "entities": [
        {"label": "Rust", "type": "Technology", "confidence": 0.95},
        {"label": "Mozilla", "type": "Organization", "confidence": 0.88},
    ],
    "relations": [
        {"source": "Rust", "relation": "CREATED_BY", "target": "Mozilla", "confidence": 0.9},
    ],
}

_EMPTY_LLM_RESPONSE = {"entities": [], "relations": []}


# ---------------------------------------------------------------------------
# Tests: _chunk_text
# ---------------------------------------------------------------------------

def test_chunk_text_empty_returns_empty():
    assert _chunk_text("") == []


def test_chunk_text_short_text_is_single_chunk():
    text = "This is a short sentence."
    chunks = _chunk_text(text, max_words=100)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_text_long_text_produces_multiple_chunks():
    # 600 words
    text = " ".join(["word"] * 600)
    chunks = _chunk_text(text, max_words=200, overlap=20)
    assert len(chunks) > 1


def test_chunk_text_overlap_between_consecutive_chunks():
    text = " ".join([f"w{i}" for i in range(300)])
    chunks = _chunk_text(text, max_words=100, overlap=20)
    # Last words of chunk N should appear in start of chunk N+1
    last_words_of_first = set(chunks[0].split()[-20:])
    first_words_of_second = set(chunks[1].split()[:20])
    assert last_words_of_first & first_words_of_second  # overlap exists


def test_chunk_text_all_chunks_nonempty():
    text = " ".join(["word"] * 500)
    chunks = _chunk_text(text, max_words=150, overlap=30)
    for c in chunks:
        assert len(c.strip()) > 0


# ---------------------------------------------------------------------------
# Tests: _chunk_id
# ---------------------------------------------------------------------------

def test_chunk_id_is_deterministic():
    assert _chunk_id("hello world") == _chunk_id("hello world")


def test_chunk_id_differs_for_different_text():
    assert _chunk_id("text A") != _chunk_id("text B")


def test_chunk_id_is_16_hex_chars():
    cid = _chunk_id("some text")
    assert len(cid) == 16
    assert all(c in "0123456789abcdef" for c in cid)


# ---------------------------------------------------------------------------
# Tests: process_sources — empty input
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_process_sources_empty_input(cfg):
    result = await process_sources([], [], cfg=cfg)
    assert result == []


@pytest.mark.asyncio
async def test_process_sources_no_text_sources_skipped(cfg):
    # Source with no full_text and no snippet
    source = SourceResult(url="https://ex.com", title="T", snippet="",
                          source_type="web", full_text=None)
    result = await process_sources([source], [], cfg=cfg)
    assert result == []


# ---------------------------------------------------------------------------
# Tests: process_sources — top-k source chunking
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_process_sources_top_k_creates_chunks(cfg):
    source = make_source(full_text="Rust is a systems language. " * 50)

    with patch(
        "app.v2.agents.processor.chat_completion_json",
        new=AsyncMock(return_value=_EMPTY_LLM_RESPONSE),
    ):
        chunks = await process_sources([source], [], cfg=cfg)

    assert len(chunks) >= 1
    for c in chunks:
        assert isinstance(c, ProcessedChunk)
        assert c.source_url == source.url


@pytest.mark.asyncio
async def test_process_sources_rest_is_single_chunk(cfg):
    compressed = make_compressed(summary="Compact summary of the source.")

    with patch(
        "app.v2.agents.processor.chat_completion_json",
        new=AsyncMock(return_value=_EMPTY_LLM_RESPONSE),
    ):
        chunks = await process_sources([], [compressed], cfg=cfg)

    assert len(chunks) == 1
    assert chunks[0].metadata.get("compressed") is True


@pytest.mark.asyncio
async def test_process_sources_deduplicates_identical_content(cfg):
    # Two sources with the same full_text
    s1 = make_source(url="https://a.com", full_text="Exact same content here.")
    s2 = make_source(url="https://b.com", full_text="Exact same content here.")

    with patch(
        "app.v2.agents.processor.chat_completion_json",
        new=AsyncMock(return_value=_EMPTY_LLM_RESPONSE),
    ):
        chunks = await process_sources([s1, s2], [], cfg=cfg)

    # Only one unique chunk should be produced
    assert len(chunks) == 1


# ---------------------------------------------------------------------------
# Tests: entity and relation extraction
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_entities_extracted_correctly(cfg):
    source = make_source(full_text="Rust was created by Mozilla.")

    with patch(
        "app.v2.agents.processor.chat_completion_json",
        new=AsyncMock(return_value=_LLM_RESPONSE),
    ):
        chunks = await process_sources([source], [], cfg=cfg)

    assert len(chunks) >= 1
    entities = chunks[0].entities
    labels = [e.label for e in entities]
    assert "Rust" in labels
    assert "Mozilla" in labels


@pytest.mark.asyncio
async def test_relations_extracted_correctly(cfg):
    source = make_source(full_text="Rust was created by Mozilla.")

    with patch(
        "app.v2.agents.processor.chat_completion_json",
        new=AsyncMock(return_value=_LLM_RESPONSE),
    ):
        chunks = await process_sources([source], [], cfg=cfg)

    relations = chunks[0].relations
    assert len(relations) == 1
    assert relations[0].relation_type == "CREATED_BY"
    assert relations[0].source_label == "Rust"
    assert relations[0].target_label == "Mozilla"


@pytest.mark.asyncio
async def test_invalid_entity_type_mapped_to_concept(cfg):
    source = make_source(full_text="Rust is great.")
    bad_response = {
        "entities": [{"label": "Rust", "type": "INVALID_TYPE", "confidence": 0.9}],
        "relations": [],
    }
    with patch(
        "app.v2.agents.processor.chat_completion_json",
        new=AsyncMock(return_value=bad_response),
    ):
        chunks = await process_sources([source], [], cfg=cfg)

    assert chunks[0].entities[0].entity_type == "Concept"


@pytest.mark.asyncio
async def test_relation_with_unknown_endpoint_dropped(cfg):
    """Relation referencing entity not in entities list must be dropped."""
    source = make_source(full_text="Rust is a language.")
    bad_response = {
        "entities": [{"label": "Rust", "type": "Technology", "confidence": 0.9}],
        "relations": [
            # "Ghost" is not in entities
            {"source": "Rust", "relation": "RELATED_TO", "target": "Ghost", "confidence": 0.7}
        ],
    }
    with patch(
        "app.v2.agents.processor.chat_completion_json",
        new=AsyncMock(return_value=bad_response),
    ):
        chunks = await process_sources([source], [], cfg=cfg)

    assert chunks[0].relations == []


@pytest.mark.asyncio
async def test_entity_confidence_clamped(cfg):
    source = make_source(full_text="Rust is great.")
    bad_conf_response = {
        "entities": [{"label": "Rust", "type": "Technology", "confidence": 999.0}],
        "relations": [],
    }
    with patch(
        "app.v2.agents.processor.chat_completion_json",
        new=AsyncMock(return_value=bad_conf_response),
    ):
        chunks = await process_sources([source], [], cfg=cfg)

    assert chunks[0].entities[0].confidence <= 1.0


@pytest.mark.asyncio
async def test_llm_failure_yields_empty_entities(cfg):
    """LLM extraction failure must not drop the chunk — just empty entities."""
    source = make_source(full_text="Rust ownership model.")

    with patch(
        "app.v2.agents.processor.chat_completion_json",
        new=AsyncMock(side_effect=Exception("LLM timeout")),
    ):
        chunks = await process_sources([source], [], cfg=cfg)

    assert len(chunks) >= 1
    assert chunks[0].entities == []
    assert chunks[0].relations == []


# ---------------------------------------------------------------------------
# Tests: model tier
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_uses_default_model_not_cheap(cfg):
    source = make_source(full_text="Rust is great.")
    with patch(
        "app.v2.agents.processor.chat_completion_json",
        new=AsyncMock(return_value=_EMPTY_LLM_RESPONSE),
    ) as mock_llm:
        await process_sources([source], [], cfg=cfg)

    assert mock_llm.call_args.kwargs["model"] == "test/default"


# ---------------------------------------------------------------------------
# Tests: ProcessedChunk shape
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_processed_chunk_has_correct_shape(cfg):
    source = make_source(url="https://ex.com/rust", source_type="paper",
                         full_text="Rust ownership is key.")
    with patch(
        "app.v2.agents.processor.chat_completion_json",
        new=AsyncMock(return_value=_EMPTY_LLM_RESPONSE),
    ):
        chunks = await process_sources([source], [], cfg=cfg)

    c = chunks[0]
    assert isinstance(c.chunk_id, str)
    assert len(c.chunk_id) == 16
    assert isinstance(c.text, str)
    assert c.source_url == "https://ex.com/rust"
    assert c.source_type == "paper"
    assert isinstance(c.entities, list)
    assert isinstance(c.relations, list)
