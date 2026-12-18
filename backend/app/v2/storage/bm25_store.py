"""
TraceMind v2 — SQLite FTS5 BM25 implementation of KeywordStore.

Provides fast lexical / BM25 retrieval alongside ChromaVectorStore and
SQLiteGraphStore. Supports multi-column BM25 weighting (title, topic, keywords,
text), metadata filtering (user_id, source_type, topic, conversation_id), and
safe FTS5 query tokenization so arbitrary user punctuation never causes syntax
errors.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import aiosqlite

from app.v2.storage.keyword_store import (
    KeywordDocument,
    KeywordSearchResult,
    KeywordStore,
)

# Stopwords stripped from FTS5 OR queries to reduce noise
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "i", "in", "is", "it", "me",
    "my", "of", "on", "or", "our", "tell", "that", "the", "their", "them",
    "this", "to", "us", "was", "we", "what", "when", "where", "which", "who",
    "why", "with", "you", "your",
})


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _tokenize_for_fts(query: str) -> list[str]:
    """Extract safe alphanumeric/underscore tokens for FTS5 MATCH queries."""
    tokens = re.findall(r"[A-Za-z0-9_]+", query.lower())
    meaningful = [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]
    if not meaningful:
        meaningful = [t for t in tokens if t]
    # Deduplicate preserving order
    seen: set[str] = set()
    ordered: list[str] = []
    for tok in meaningful:
        if tok not in seen:
            seen.add(tok)
            ordered.append(tok)
    return ordered[:16]


def _build_fts_match(query: str) -> str:
    """Build a safe FTS5 MATCH expression using prefix/OR matching."""
    tokens = _tokenize_for_fts(query)
    if not tokens:
        return ""
    # Double-quote each token to prevent reserved keyword collisions (AND/OR/NOT/NEAR)
    return " OR ".join(f'"{tok}"*' if len(tok) >= 4 else f'"{tok}"' for tok in tokens)


class SQLiteBM25Store(KeywordStore):
    """Async SQLite FTS5 store implementing BM25 keyword retrieval."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._conn: Optional[aiosqlite.Connection] = None

    async def _get_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            if self._db_path != ":memory:":
                Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = await aiosqlite.connect(self._db_path)
            self._conn.row_factory = aiosqlite.Row
            await self._conn.execute("PRAGMA journal_mode=WAL")
        return self._conn

    async def initialize(self) -> None:
        conn = await self._get_conn()
        await conn.executescript("""
            CREATE TABLE IF NOT EXISTS bm25_docs (
                doc_id          TEXT PRIMARY KEY,
                title           TEXT NOT NULL DEFAULT '',
                topic           TEXT NOT NULL DEFAULT '',
                keywords        TEXT NOT NULL DEFAULT '',
                text            TEXT NOT NULL,
                user_id         TEXT NOT NULL DEFAULT '',
                conversation_id TEXT NOT NULL DEFAULT '',
                source_type     TEXT NOT NULL DEFAULT '',
                metadata_json   TEXT NOT NULL DEFAULT '{}',
                updated_at      TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_bm25_user ON bm25_docs(user_id);
            CREATE INDEX IF NOT EXISTS idx_bm25_source_type ON bm25_docs(source_type);
            CREATE INDEX IF NOT EXISTS idx_bm25_topic ON bm25_docs(topic);

            CREATE VIRTUAL TABLE IF NOT EXISTS bm25_fts USING fts5(
                doc_id UNINDEXED,
                title,
                topic,
                keywords,
                text,
                tokenize='porter unicode61'
            );
        """)
        await conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def upsert(self, documents: list[KeywordDocument]) -> None:
        if not documents:
            return
        conn = await self._get_conn()
        now = _now_iso()
        for doc in documents:
            meta = dict(doc.metadata or {})
            user_id = str(meta.get("user_id", ""))
            conversation_id = str(meta.get("conversation_id", ""))
            source_type = str(meta.get("source_type", ""))
            topic = doc.topic or str(meta.get("topic", ""))
            title = doc.title or str(meta.get("source_title", meta.get("title", "")))

            await conn.execute(
                """
                INSERT INTO bm25_docs (
                    doc_id, title, topic, keywords, text,
                    user_id, conversation_id, source_type, metadata_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    title           = excluded.title,
                    topic           = excluded.topic,
                    keywords        = excluded.keywords,
                    text            = excluded.text,
                    user_id         = excluded.user_id,
                    conversation_id = excluded.conversation_id,
                    source_type     = excluded.source_type,
                    metadata_json   = excluded.metadata_json,
                    updated_at      = excluded.updated_at
                """,
                (
                    doc.doc_id,
                    title,
                    topic,
                    doc.keywords,
                    doc.text,
                    user_id,
                    conversation_id,
                    source_type,
                    json.dumps(meta),
                    now,
                ),
            )
            await conn.execute("DELETE FROM bm25_fts WHERE doc_id = ?", (doc.doc_id,))
            await conn.execute(
                "INSERT INTO bm25_fts (doc_id, title, topic, keywords, text) VALUES (?, ?, ?, ?, ?)",
                (doc.doc_id, title, topic, doc.keywords, doc.text),
            )
        await conn.commit()

    async def search(
        self,
        query: str,
        *,
        n_results: int = 10,
        filter_metadata: Optional[dict[str, Any]] = None,
    ) -> list[KeywordSearchResult]:
        fts_match = _build_fts_match(query)
        if not fts_match:
            return []

        conn = await self._get_conn()
        where_clauses = ["bm25_fts MATCH ?"]
        params: list[Any] = [fts_match]

        if filter_metadata:
            for key in ("user_id", "conversation_id", "source_type", "topic"):
                val = filter_metadata.get(key)
                if val is not None and val != "":
                    where_clauses.append(f"d.{key} = ?")
                    params.append(str(val))

        where_sql = " AND ".join(where_clauses)
        # bm25() weights: doc_id=0, title=2.0, topic=2.5, keywords=2.0, text=1.0
        # SQLite bm25() returns negative numbers (more negative = better match)
        sql = f"""
            SELECT
                d.doc_id,
                d.title,
                d.topic,
                d.keywords,
                d.text,
                d.metadata_json,
                bm25(bm25_fts, 0.0, 2.0, 2.5, 2.0, 1.0) AS raw_bm25
            FROM bm25_fts
            JOIN bm25_docs d ON d.doc_id = bm25_fts.doc_id
            WHERE {where_sql}
            ORDER BY raw_bm25 ASC
            LIMIT ?
        """
        params.append(max(1, n_results))

        async with conn.execute(sql, params) as cursor:
            rows = await cursor.fetchall()

        results: list[KeywordSearchResult] = []
        for row in rows:
            raw_score = float(row["raw_bm25"] or 0.0)
            # Convert negative SQLite BM25 into monotonic (0, 1] score
            magnitude = abs(raw_score)
            norm_score = magnitude / (1.0 + magnitude) if magnitude > 0 else 0.1
            results.append(
                KeywordSearchResult(
                    doc_id=row["doc_id"],
                    text=row["text"],
                    title=row["title"],
                    topic=row["topic"],
                    keywords=row["keywords"],
                    metadata=json.loads(row["metadata_json"] or "{}"),
                    score=round(min(1.0, max(0.01, norm_score)), 4),
                )
            )
        return results

    async def delete(self, doc_ids: list[str]) -> None:
        if not doc_ids:
            return
        conn = await self._get_conn()
        placeholders = ",".join("?" for _ in doc_ids)
        await conn.execute(f"DELETE FROM bm25_fts WHERE doc_id IN ({placeholders})", doc_ids)
        await conn.execute(f"DELETE FROM bm25_docs WHERE doc_id IN ({placeholders})", doc_ids)
        await conn.commit()

    async def count(self) -> int:
        conn = await self._get_conn()
        async with conn.execute("SELECT COUNT(*) AS cnt FROM bm25_docs") as cursor:
            row = await cursor.fetchone()
        return int(row["cnt"]) if row else 0
