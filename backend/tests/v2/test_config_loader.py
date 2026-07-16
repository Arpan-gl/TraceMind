"""
Unit tests for app.v2.config_loader (Build Order Step 1).

These tests run without any real API keys and without a live DB.
They use a temporary config.yaml to verify the loader works correctly.
"""

from __future__ import annotations

import os
import textwrap
from pathlib import Path

import pytest

from app.v2.config_loader import (
    V2Config,
    _build_v2_config,
    _find_config_yaml,
    _load_raw,
    get_v2_config,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

MINIMAL_YAML = textwrap.dedent("""\
    llm:
      default_model: "test/default-model"
      cheap_model: "test/cheap-model"
      base_url: "https://openrouter.ai/api/v1"
      timeout_seconds: 30
      max_tokens: 2048

    stt:
      provider: "groq"
      model: "whisper-large-v3"
      timeout_seconds: 20

    search:
      primary: "duckduckgo"
      fallback: "duckduckgo"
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
      sqlite_path: "data/test.db"
      chroma_path: "data/test_chroma"
      raw_docs_path: "data/test_raw"
      chroma_collection: "test_collection"

    logging:
      log_file: "data/logs/test.jsonl"
      level: "DEBUG"
""")


@pytest.fixture(autouse=True)
def clear_config_cache():
    """Ensure each test gets a fresh config (cache cleared before and after)."""
    get_v2_config.cache_clear()
    yield
    get_v2_config.cache_clear()


@pytest.fixture()
def tmp_config(tmp_path: Path) -> Path:
    """Write MINIMAL_YAML to a temp file and return its path."""
    p = tmp_path / "config.yaml"
    p.write_text(MINIMAL_YAML, encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# Tests: _load_raw
# ---------------------------------------------------------------------------

def test_load_raw_returns_dict(tmp_config: Path):
    raw = _load_raw(tmp_config)
    assert isinstance(raw, dict)
    assert "llm" in raw
    assert "storage" in raw


# ---------------------------------------------------------------------------
# Tests: _build_v2_config
# ---------------------------------------------------------------------------

def test_build_parses_llm_section(tmp_config: Path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    raw = _load_raw(tmp_config)
    cfg = _build_v2_config(raw)

    assert cfg.llm.default_model == "test/default-model"
    assert cfg.llm.cheap_model == "test/cheap-model"
    assert cfg.llm.timeout_seconds == 30
    assert cfg.llm.max_tokens == 2048


def test_build_parses_stt_section(tmp_config: Path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_STT_MODEL", raising=False)
    raw = _load_raw(tmp_config)
    cfg = _build_v2_config(raw)

    assert cfg.stt.provider == "groq"
    assert cfg.stt.model == "whisper-large-v3"
    assert cfg.stt.timeout_seconds == 20


def test_build_parses_storage_section(tmp_config: Path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    raw = _load_raw(tmp_config)
    cfg = _build_v2_config(raw)

    assert cfg.storage.sqlite_path == "data/test.db"
    assert cfg.storage.chroma_collection == "test_collection"


def test_build_parses_research_limits(tmp_config: Path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    raw = _load_raw(tmp_config)
    cfg = _build_v2_config(raw)

    assert cfg.research.max_revision_rounds == 2
    assert cfg.research.top_k_full_scrape == 5


def test_api_keys_come_from_env_not_yaml(tmp_config: Path, monkeypatch):
    """Model IDs and secrets must not bleed into each other's config scope."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    monkeypatch.setenv("GROQ_API_KEY", "groq-test-key")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")

    raw = _load_raw(tmp_config)
    cfg = _build_v2_config(raw)

    assert cfg.openrouter_api_key == "or-test-key"
    assert cfg.groq_api_key == "groq-test-key"
    assert cfg.tavily_api_key == "tvly-test-key"


def test_tavily_key_none_when_not_set(tmp_config: Path, monkeypatch):
    """If TAVILY_API_KEY is absent, tavily_api_key must be None (not empty string)."""
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    raw = _load_raw(tmp_config)
    cfg = _build_v2_config(raw)

    assert cfg.tavily_api_key is None


# ---------------------------------------------------------------------------
# Tests: _find_config_yaml (env override path)
# ---------------------------------------------------------------------------

def test_find_config_yaml_via_env(tmp_config: Path, monkeypatch):
    monkeypatch.setenv("V2_CONFIG_PATH", str(tmp_config))
    found = _find_config_yaml()
    assert found == tmp_config


def test_find_config_yaml_missing_env_path_raises(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("V2_CONFIG_PATH", str(tmp_path / "nonexistent.yaml"))
    with pytest.raises(FileNotFoundError, match="V2_CONFIG_PATH"):
        _find_config_yaml()


# ---------------------------------------------------------------------------
# Tests: get_v2_config (singleton + cache)
# ---------------------------------------------------------------------------

def test_get_v2_config_returns_v2config(tmp_config: Path, monkeypatch):
    monkeypatch.setenv("V2_CONFIG_PATH", str(tmp_config))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    cfg = get_v2_config()
    assert isinstance(cfg, V2Config)


def test_get_v2_config_is_cached(tmp_config: Path, monkeypatch):
    monkeypatch.setenv("V2_CONFIG_PATH", str(tmp_config))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    cfg1 = get_v2_config()
    cfg2 = get_v2_config()
    # Same object from cache
    assert cfg1 is cfg2


def test_no_model_id_hardcoded_in_source():
    """
    Regression guard: no literal model ID strings should appear in
    config_loader.py itself — all values come from the YAML.
    """
    import app.v2.config_loader as module
    import inspect

    source = inspect.getsource(module)
    # These would be hardcoded model ids if present — they must not appear
    forbidden = ["gemini-flash", "llama-3", "gpt-4", "claude-3"]
    for token in forbidden:
        assert token not in source, (
            f"Hardcoded model token '{token}' found in config_loader.py source. "
            "Model ids must only live in config.yaml."
        )
