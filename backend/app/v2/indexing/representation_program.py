"""
TraceMind v2 — AutoIndex Representation Program (arXiv:2607.18603).

Treats document and studied-chat representation as an explicit, versioned,
executable transformation program that runs at ingestion time with zero LLM
latency overhead during retrieval.

Transformations applied deterministically per RepresentationConfig:
  1. Noise & boilerplate stripping (markdown/HTML/control sequences)
  2. Optional LaTeX delimiter normalization (keeps symbols searchable in BM25)
  3. Identifier splitting (CamelCase / snake_case -> searchable tokens)
  4. Acronym / synonym expansion from learned rule dictionary
  5. Overlapping sentence-aware chunking
  6. Topic/title breadcrumb injection + lexical keyword extraction for BM25
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import aiosqlite

_DEFAULT_ACRONYMS: dict[str, str] = {
    "rag": "retrieval augmented generation",
    "rrf": "reciprocal rank fusion",
    "bm25": "best matching 25 lexical search",
    "llm": "large language model",
    "rl": "reinforcement learning",
    "oapl": "optimal advantage policy optimization lagged inference",
    "karl": "knowledge agents via reinforcement learning",
    "stt": "speech to text",
    "tts": "text to speech",
    "sse": "server sent events",
    "fts": "full text search",
}

_STOPWORDS = frozenset({
    "about", "above", "after", "again", "against", "all", "also", "and", "any",
    "are", "because", "been", "before", "being", "below", "between", "both",
    "but", "can", "could", "did", "does", "doing", "down", "during", "each",
    "few", "for", "from", "further", "had", "has", "have", "having", "here",
    "how", "into", "its", "just", "more", "most", "not", "now", "off", "once",
    "only", "other", "our", "out", "over", "own", "same", "should", "some",
    "such", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "through", "too", "under", "until", "very", "was",
    "were", "what", "when", "where", "which", "while", "who", "will", "with",
    "would", "your",
})

_BOILERPLATE_RE = re.compile(
    r"(?im)^(cookie policy|accept cookies|subscribe to|sign up for|all rights reserved|"
    r"privacy policy|terms of service|skip to content|table of contents).*$"
)
_URL_RE = re.compile(r"https?://\S+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_LATEX_CMD_RE = re.compile(r"\\([A-Za-z]+)")


@dataclass
class RepresentationConfig:
    """Declarative representation program parameters optimized by AutoIndex."""

    program_id: str = "default_v1"
    version: int = 1
    strip_urls: bool = True
    strip_boilerplate: bool = True
    normalize_latex: bool = True
    split_identifiers: bool = True
    prepend_topic_breadcrumb: bool = True
    prepend_title: bool = True
    extract_keywords: bool = True
    expand_acronyms: bool = True
    max_chunk_words: int = 320
    overlap_words: int = 48
    max_keywords: int = 16
    topic_boost_repeat: int = 1
    synonym_rules: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RepresentationConfig":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


@dataclass
class RepresentedChunk:
    """Output unit produced by a RepresentationProgram for all 3 stores."""

    chunk_id: str
    raw_text: str
    represented_text: str
    title: str
    topic: str
    keywords: str
    chunk_index: int
    source_url: str
    source_type: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _split_identifier_tokens(text: str) -> list[str]:
    """Expand CamelCase and snake_case tokens into readable sub-tokens."""
    extras: list[str] = []
    for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text):
        if "_" in token:
            parts = [p for p in token.split("_") if len(p) > 1]
            extras.extend(parts)
        elif any(c.isupper() for c in token[1:]) and any(c.islower() for c in token):
            parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)", token)
            if len(parts) > 1:
                extras.extend(parts)
    return extras


def _extract_keywords(text: str, topic: str, title: str, limit: int) -> list[str]:
    """Extract high-signal lexical keywords by frequency + domain weighting."""
    scores: dict[str, float] = {}
    for src, weight in ((topic, 3.0), (title, 2.0), (text, 1.0)):
        for tok in re.findall(r"[A-Za-z0-9_]{3,}", src.lower()):
            if tok in _STOPWORDS or tok.isdigit():
                continue
            scores[tok] = scores.get(tok, 0.0) + weight
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [tok for tok, _ in ranked[:limit]]


class RepresentationProgram:
    """Executable AutoIndex document/chat representation transformer."""

    def __init__(self, config: Optional[RepresentationConfig] = None) -> None:
        self.config = config or RepresentationConfig()

    def clean_text(self, raw_text: str) -> str:
        text = raw_text or ""
        text = _HTML_TAG_RE.sub(" ", text)
        if self.config.strip_boilerplate:
            text = _BOILERPLATE_RE.sub("", text)
        if self.config.strip_urls:
            text = _URL_RE.sub(" ", text)
        if self.config.normalize_latex:
            text = _LATEX_CMD_RE.sub(r" \1 ", text)
            text = text.replace("$", " ").replace("{", " ").replace("}", " ")
        text = re.sub(r"[`*_#>|]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _chunk_words(self, text: str) -> list[str]:
        words = text.split()
        if not words:
            return []
        max_w = max(40, int(self.config.max_chunk_words))
        overlap = max(0, min(int(self.config.overlap_words), max_w // 2))
        chunks: list[str] = []
        start = 0
        while start < len(words):
            end = min(start + max_w, len(words))
            chunks.append(" ".join(words[start:end]))
            if end == len(words):
                break
            start = end - overlap
        return chunks

    def _build_keyword_string(self, chunk_text: str, topic: str, title: str) -> str:
        terms: list[str] = []
        if self.config.extract_keywords:
            terms.extend(_extract_keywords(chunk_text, topic, title, self.config.max_keywords))
        if self.config.split_identifiers:
            terms.extend(_split_identifier_tokens(f"{title} {topic} {chunk_text}"))
        if self.config.expand_acronyms:
            merged_rules = {**_DEFAULT_ACRONYMS, **{k.lower(): v for k, v in self.config.synonym_rules.items()}}
            lower_tokens = set(re.findall(r"[a-z0-9_]+", f"{topic} {title} {chunk_text}".lower()))
            for abbr, expansion in merged_rules.items():
                if abbr in lower_tokens:
                    terms.extend(expansion.split())
        # Deduplicate preserving order
        seen: set[str] = set()
        unique: list[str] = []
        for term in terms:
            t = term.lower().strip()
            if t and t not in seen:
                seen.add(t)
                unique.append(t)
        return " ".join(unique[: max(self.config.max_keywords * 2, 24)])

    def transform_document(
        self,
        raw_text: str,
        *,
        title: str = "",
        topic: str = "",
        source_type: str = "web",
        source_url: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> list[RepresentedChunk]:
        """Transform raw text into retrieval-optimized chunks."""
        cleaned = self.clean_text(raw_text)
        if not cleaned:
            return []

        raw_chunks = self._chunk_words(cleaned)
        base_meta = dict(metadata or {})
        out: list[RepresentedChunk] = []

        header_parts: list[str] = []
        if self.config.prepend_topic_breadcrumb and topic:
            repeat = max(1, min(3, int(self.config.topic_boost_repeat)))
            header_parts.append(" ".join([f"Topic: {topic}"] * repeat))
        if self.config.prepend_title and title:
            header_parts.append(f"Title: {title}")
        if source_type:
            header_parts.append(f"Source: {source_type}")
        header = f"[{' | '.join(header_parts)}] " if header_parts else ""

        for idx, chunk_body in enumerate(raw_chunks):
            keywords = self._build_keyword_string(chunk_body, topic, title)
            represented_text = f"{header}{chunk_body}".strip()
            digest = hashlib.sha256(f"{source_url}:{idx}:{chunk_body}".encode("utf-8")).hexdigest()[:16]
            chunk_meta = {
                **base_meta,
                "topic": topic or base_meta.get("topic", ""),
                "source_title": title or base_meta.get("source_title", ""),
                "source_type": source_type,
                "source_url": source_url,
                "program_id": self.config.program_id,
                "program_version": self.config.version,
            }
            out.append(
                RepresentedChunk(
                    chunk_id=digest,
                    raw_text=chunk_body,
                    represented_text=represented_text,
                    title=title,
                    topic=topic,
                    keywords=keywords,
                    chunk_index=idx,
                    source_url=source_url,
                    source_type=source_type,
                    metadata=chunk_meta,
                )
            )
        return out


async def save_representation_program(
    db_path: str,
    config: RepresentationConfig,
    score: float = 0.0,
) -> None:
    """Persist the active AutoIndex RepresentationConfig to SQLite."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(tz=timezone.utc).isoformat()
    async with aiosqlite.connect(db_path) as conn:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS representation_programs (
                program_id  TEXT PRIMARY KEY,
                version     INTEGER NOT NULL,
                config_json TEXT NOT NULL,
                score       REAL NOT NULL DEFAULT 0.0,
                is_active   INTEGER NOT NULL DEFAULT 1,
                updated_at  TEXT NOT NULL
            )
        """)
        await conn.execute("UPDATE representation_programs SET is_active = 0")
        await conn.execute(
            """
            INSERT INTO representation_programs (program_id, version, config_json, score, is_active, updated_at)
            VALUES (?, ?, ?, ?, 1, ?)
            ON CONFLICT(program_id) DO UPDATE SET
                version     = excluded.version,
                config_json = excluded.config_json,
                score       = excluded.score,
                is_active   = 1,
                updated_at  = excluded.updated_at
            """,
            (config.program_id, config.version, json.dumps(config.to_dict()), score, now),
        )
        await conn.commit()


async def load_active_representation_program(db_path: str) -> RepresentationConfig:
    """Load the active RepresentationConfig from SQLite, or return default."""
    if not Path(db_path).exists():
        return RepresentationConfig()
    async with aiosqlite.connect(db_path) as conn:
        conn.row_factory = aiosqlite.Row
        async with conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='representation_programs'"
        ) as cur:
            if await cur.fetchone() is None:
                return RepresentationConfig()
        async with conn.execute(
            "SELECT config_json FROM representation_programs WHERE is_active = 1 ORDER BY updated_at DESC LIMIT 1"
        ) as cur:
            row = await cur.fetchone()
    if row is None:
        return RepresentationConfig()
    return RepresentationConfig.from_dict(json.loads(row["config_json"]))
