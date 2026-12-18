"""
TraceMind v2 — Config Loader
Reads config.yaml and exposes a singleton V2Config dataclass.
All agents must call get_v2_config() to access model names, timeouts, etc.
No model ID or timeout value may appear as a literal string in agent code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv


# Load the repository .env for local runs. Docker Compose injects the same
# values into the container environment, so this is harmless there.
load_dotenv(Path(__file__).resolve().parents[3] / ".env")


# ---------------------------------------------------------------------------
# Dataclasses — mirror config.yaml sections exactly so IDE auto-complete works
# ---------------------------------------------------------------------------

@dataclass
class LLMConfig:
    default_model: str
    cheap_model: str
    base_url: str
    timeout_seconds: int
    max_tokens: int


@dataclass
class STTConfig:
    provider: str
    model: str
    timeout_seconds: int


@dataclass
class SearchConfig:
    primary: str
    fallback: str
    max_results: int
    timeout_seconds: int


@dataclass
class CrawlConfig:
    timeout_seconds: int
    max_bytes: int


@dataclass
class ResearchConfig:
    query_rounds: int
    subquestions_per_round: int
    top_k_full_scrape: int
    max_revision_rounds: int


@dataclass
class StorageConfig:
    sqlite_path: str
    chroma_path: str
    raw_docs_path: str
    chroma_collection: str
    chroma_host: str = ""
    chroma_port: int = 8000


@dataclass
class LoggingConfig:
    log_file: str
    level: str


@dataclass
class HybridConfig:
    rrf_k: int = 60
    vector_weight: float = 1.0
    graph_weight: float = 1.05
    bm25_weight: float = 1.0
    sufficiency_threshold: float = 0.42
    max_evidence_chars: int = 7000


@dataclass
class KARLConfig:
    max_steps: int = 2
    compression_char_threshold: int = 5500


@dataclass
class OAPLConfig:
    beta1: float = 0.5
    beta2: float = 0.1
    num_candidates: int = 1


@dataclass
class V2Config:
    llm: LLMConfig
    stt: STTConfig
    search: SearchConfig
    crawl: CrawlConfig
    research: ResearchConfig
    storage: StorageConfig
    logging: LoggingConfig
    hybrid: HybridConfig = field(default_factory=HybridConfig)
    karl: KARLConfig = field(default_factory=KARLConfig)
    oapl: OAPLConfig = field(default_factory=OAPLConfig)

    # API keys are NOT in config.yaml — they come from environment variables
    # only, to keep secrets out of the yaml file.
    openrouter_api_key: str = field(default="", repr=False)
    groq_api_key: str = field(default="", repr=False)
    # ASSUMPTION: Tavily is optional; if not set, the search layer falls back
    # to DuckDuckGo without raising an error.
    tavily_api_key: Optional[str] = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def _find_config_yaml() -> Path:
    """
    Locate config.yaml.  Search order:
    1. V2_CONFIG_PATH env var (explicit override for tests / Docker)
    2. Directory containing this file (i.e. backend/app/v2/) — walks up until
       it finds the file or hits the repo root.
    3. Falls back to backend/config.yaml relative to the repo root.
    """
    # Env override
    env_path = os.getenv("V2_CONFIG_PATH")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"V2_CONFIG_PATH points to non-existent file: {env_path}")

    # Working directory (e.g. /app/config.yaml when package is installed in site-packages)
    cwd_yaml = Path.cwd() / "config.yaml"
    if cwd_yaml.is_file():
        return cwd_yaml

    # Walk up from this file's directory looking for config.yaml
    here = Path(__file__).resolve().parent
    for candidate in [here, *here.parents]:
        yaml_file = candidate / "config.yaml"
        if yaml_file.is_file():
            return yaml_file
        # Stop at repo root (contains .git)
        if (candidate / ".git").exists():
            # One more try: config.yaml inside backend/
            backend_yaml = candidate / "backend" / "config.yaml"
            if backend_yaml.is_file():
                return backend_yaml
            break

    raise FileNotFoundError(
        "config.yaml not found.  Set V2_CONFIG_PATH env var or place config.yaml "
        "in the backend/ directory."
    )


def _load_raw(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build_v2_config(raw: dict) -> V2Config:
    llm_raw = raw.get("llm", {})
    stt_raw = raw.get("stt", {})
    search_raw = raw.get("search", {})
    crawl_raw = raw.get("crawl", {})
    research_raw = raw.get("research", {})
    storage_raw = raw.get("storage", {})
    logging_raw = raw.get("logging", {})
    hybrid_raw = raw.get("hybrid", {})
    karl_raw = raw.get("karl", {})
    oapl_raw = raw.get("oapl", {})

    cfg = V2Config(
        llm=LLMConfig(
            default_model=llm_raw["default_model"],
            cheap_model=llm_raw["cheap_model"],
            base_url=llm_raw.get("base_url", "https://openrouter.ai/api/v1"),
            timeout_seconds=int(llm_raw.get("timeout_seconds", 30)),
            max_tokens=int(llm_raw.get("max_tokens", 2048)),
        ),
        stt=STTConfig(
            provider=stt_raw.get("provider", "groq"),
            model=os.getenv("GROQ_STT_MODEL") or stt_raw["model"],
            timeout_seconds=int(stt_raw.get("timeout_seconds", 20)),
        ),
        search=SearchConfig(
            primary=search_raw.get("primary", "duckduckgo"),
            fallback=search_raw.get("fallback", "duckduckgo"),
            max_results=int(search_raw.get("max_results", 10)),
            timeout_seconds=int(search_raw.get("timeout_seconds", 15)),
        ),
        crawl=CrawlConfig(
            timeout_seconds=int(crawl_raw.get("timeout_seconds", 20)),
            max_bytes=int(crawl_raw.get("max_bytes", 500_000)),
        ),
        research=ResearchConfig(
            query_rounds=int(research_raw.get("query_rounds", 2)),
            subquestions_per_round=int(research_raw.get("subquestions_per_round", 4)),
            top_k_full_scrape=int(research_raw.get("top_k_full_scrape", 5)),
            max_revision_rounds=int(research_raw.get("max_revision_rounds", 2)),
        ),
        storage=StorageConfig(
            sqlite_path=storage_raw.get("sqlite_path", "data/tracemind_v2.db"),
            chroma_path=storage_raw.get("chroma_path", "data/chroma"),
            raw_docs_path=storage_raw.get("raw_docs_path", "data/raw"),
            chroma_collection=storage_raw.get("chroma_collection", "tracemind_wiki"),
            chroma_host=os.getenv("CHROMA_HOST") or storage_raw.get("chroma_host", ""),
            chroma_port=int(os.getenv("CHROMA_PORT") or storage_raw.get("chroma_port", 8000)),
        ),
        logging=LoggingConfig(
            log_file=logging_raw.get("log_file", "data/logs/tracemind_v2.jsonl"),
            level=logging_raw.get("level", "INFO"),
        ),
        hybrid=HybridConfig(
            rrf_k=int(hybrid_raw.get("rrf_k", 60)),
            vector_weight=float(hybrid_raw.get("vector_weight", 1.0)),
            graph_weight=float(hybrid_raw.get("graph_weight", 1.05)),
            bm25_weight=float(hybrid_raw.get("bm25_weight", 1.0)),
            sufficiency_threshold=float(hybrid_raw.get("sufficiency_threshold", 0.42)),
            max_evidence_chars=int(hybrid_raw.get("max_evidence_chars", 7000)),
        ),
        karl=KARLConfig(
            max_steps=int(karl_raw.get("max_steps", 2)),
            compression_char_threshold=int(karl_raw.get("compression_char_threshold", 5500)),
        ),
        oapl=OAPLConfig(
            beta1=float(oapl_raw.get("beta1", 0.5)),
            beta2=float(oapl_raw.get("beta2", 0.1)),
            num_candidates=int(oapl_raw.get("num_candidates", 1)),
        ),
        # Keys come from env — never from yaml
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        tavily_api_key=(os.getenv("TAVILY_API_KEY") or "").strip() or None,
    )
    return cfg


@lru_cache(maxsize=1)
def get_v2_config() -> V2Config:
    """
    Return the singleton V2Config.  Cached after first call.
    Call get_v2_config.cache_clear() in tests to reload.
    """
    path = _find_config_yaml()
    raw = _load_raw(path)
    return _build_v2_config(raw)


# ---------------------------------------------------------------------------
# Quick smoke-test: python -m app.v2.config_loader
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    cfg = get_v2_config()
    print("✓ Config loaded successfully")
    print(f"  default_model  : {cfg.llm.default_model}")
    print(f"  cheap_model    : {cfg.llm.cheap_model}")
    print(f"  stt_model      : {cfg.stt.model}")
    print(f"  sqlite_path    : {cfg.storage.sqlite_path}")
    print(f"  chroma_path    : {cfg.storage.chroma_path}")
    print(f"  openrouter_key : {'SET' if cfg.openrouter_api_key else 'NOT SET'}")
    print(f"  groq_key       : {'SET' if cfg.groq_api_key else 'NOT SET'}")
    print(f"  tavily_key     : {'SET' if cfg.tavily_api_key else 'NOT SET (will use DuckDuckGo)'}")
