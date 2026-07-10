"""
TraceMind v2 — SQLite implementation of GraphStore.

Schema (ARCHITECTURE.md §6):
  - nodes(node_id TEXT PK, node_type, label, properties JSON,
          created_at, updated_at)
  - edges(edge_id TEXT PK, source_id, target_id, relation,
          probability REAL, evidence_count INT, freshness TEXT,
          confidence REAL, properties JSON, created_at)

Uses aiosqlite for async I/O.  The upgrade seam: to swap this for Neo4j,
create Neo4jGraphStore implementing the same GraphStore ABC and change one
line in app startup — no agent code changes required.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import aiosqlite

from app.v2.storage.graph_store import (
    EDGE_TYPES,
    NODE_TYPES,
    Edge,
    GraphSearchResult,
    GraphStore,
    Node,
)


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


def _dt_str(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() if dt else None


def _parse_dt(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    return datetime.fromisoformat(s)


def _row_to_node(row: aiosqlite.Row) -> Node:
    return Node(
        node_id=row["node_id"],
        node_type=row["node_type"],
        label=row["label"],
        properties=json.loads(row["properties"] or "{}"),
        created_at=_parse_dt(row["created_at"]),
        updated_at=_parse_dt(row["updated_at"]),
    )


def _row_to_edge(row: aiosqlite.Row) -> Edge:
    return Edge(
        edge_id=row["edge_id"],
        source_id=row["source_id"],
        target_id=row["target_id"],
        relation=row["relation"],
        probability=row["probability"],
        evidence_count=row["evidence_count"],
        freshness=_parse_dt(row["freshness"]),
        confidence=row["confidence"],
        properties=json.loads(row["properties"] or "{}"),
        created_at=_parse_dt(row["created_at"]),
    )


class SQLiteGraphStore(GraphStore):
    """
    SQLite-backed GraphStore.  Uses aiosqlite so all calls are non-blocking.

    Usage:
        store = SQLiteGraphStore("data/tracemind_v2.db")
        await store.initialize()   # call once on startup
        node = await store.upsert_node(Node(...))
        ...
        await store.close()
    """

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._conn: Optional[aiosqlite.Connection] = None

    # ------ Private helpers -----------------------------------------------

    async def _get_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            # ASSUMPTION: Path is relative to the process CWD (i.e. backend/).
            # Tests override via absolute path.
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = await aiosqlite.connect(self._db_path)
            self._conn.row_factory = aiosqlite.Row
            # WAL mode: concurrent reads during writes
            await self._conn.execute("PRAGMA journal_mode=WAL")
            await self._conn.execute("PRAGMA foreign_keys=ON")
        return self._conn

    # ------ Lifecycle -------------------------------------------------------

    async def initialize(self) -> None:
        conn = await self._get_conn()
        await conn.executescript("""
            CREATE TABLE IF NOT EXISTS nodes (
                node_id     TEXT PRIMARY KEY,
                node_type   TEXT NOT NULL,
                label       TEXT NOT NULL,
                properties  TEXT DEFAULT '{}',
                created_at  TEXT,
                updated_at  TEXT
            );

            CREATE TABLE IF NOT EXISTS edges (
                edge_id         TEXT PRIMARY KEY,
                source_id       TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
                target_id       TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
                relation        TEXT NOT NULL,
                probability     REAL NOT NULL DEFAULT 1.0,
                evidence_count  INTEGER NOT NULL DEFAULT 1,
                freshness       TEXT,
                confidence      REAL NOT NULL DEFAULT 1.0,
                properties      TEXT DEFAULT '{}',
                created_at      TEXT,
                UNIQUE(source_id, target_id, relation)
            );

            CREATE INDEX IF NOT EXISTS idx_nodes_type  ON nodes(node_type);
            CREATE INDEX IF NOT EXISTS idx_nodes_label ON nodes(label);
            CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_id);
            CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id);
            CREATE INDEX IF NOT EXISTS idx_edges_relation ON edges(relation);
        """)
        await conn.commit()

    async def close(self) -> None:
        if self._conn:
            await self._conn.close()
            self._conn = None

    # ------ Node operations -------------------------------------------------

    async def upsert_node(self, node: Node) -> Node:
        conn = await self._get_conn()
        now = _now()
        # If node exists, preserve created_at; only update updated_at
        existing = await self.get_node(node.node_id)
        created_at = existing.created_at if existing else now
        updated_at = now

        await conn.execute(
            """
            INSERT INTO nodes (node_id, node_type, label, properties, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(node_id) DO UPDATE SET
                node_type  = excluded.node_type,
                label      = excluded.label,
                properties = excluded.properties,
                updated_at = excluded.updated_at
            """,
            (
                node.node_id,
                node.node_type,
                node.label,
                json.dumps(node.properties),
                _dt_str(created_at),
                _dt_str(updated_at),
            ),
        )
        await conn.commit()
        node.created_at = created_at
        node.updated_at = updated_at
        return node

    async def get_node(self, node_id: str) -> Optional[Node]:
        conn = await self._get_conn()
        async with conn.execute(
            "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
        ) as cursor:
            row = await cursor.fetchone()
        return _row_to_node(row) if row else None

    async def delete_node(self, node_id: str) -> bool:
        conn = await self._get_conn()
        async with conn.execute(
            "DELETE FROM nodes WHERE node_id = ?", (node_id,)
        ) as cursor:
            deleted = cursor.rowcount > 0
        await conn.commit()
        return deleted

    # ------ Edge operations -------------------------------------------------

    async def upsert_edge(self, edge: Edge) -> Edge:
        conn = await self._get_conn()
        now = _now()
        # Generate edge_id if empty
        if not edge.edge_id:
            edge.edge_id = str(uuid.uuid4())

        await conn.execute(
            """
            INSERT INTO edges
              (edge_id, source_id, target_id, relation, probability,
               evidence_count, freshness, confidence, properties, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_id, target_id, relation) DO UPDATE SET
                probability    = excluded.probability,
                evidence_count = excluded.evidence_count,
                freshness      = excluded.freshness,
                confidence     = excluded.confidence,
                properties     = excluded.properties
            """,
            (
                edge.edge_id,
                edge.source_id,
                edge.target_id,
                edge.relation,
                edge.probability,
                edge.evidence_count,
                _dt_str(edge.freshness),
                edge.confidence,
                json.dumps(edge.properties),
                _dt_str(edge.created_at or now),
            ),
        )
        await conn.commit()
        if not edge.created_at:
            edge.created_at = now
        return edge

    async def get_edges(
        self,
        node_id: str,
        *,
        direction: str = "both",
        relation: Optional[str] = None,
    ) -> list[Edge]:
        conn = await self._get_conn()

        if direction == "out":
            where = "source_id = ?"
            params: list[Any] = [node_id]
        elif direction == "in":
            where = "target_id = ?"
            params = [node_id]
        else:  # both
            where = "(source_id = ? OR target_id = ?)"
            params = [node_id, node_id]

        if relation:
            where += " AND relation = ?"
            params.append(relation)

        async with conn.execute(
            f"SELECT * FROM edges WHERE {where}", params
        ) as cursor:
            rows = await cursor.fetchall()
        return [_row_to_edge(r) for r in rows]

    # ------ Traversal / search ---------------------------------------------

    async def neighbors(
        self,
        node_id: str,
        *,
        hops: int = 1,
        relation: Optional[str] = None,
    ) -> list[GraphSearchResult]:
        """BFS up to `hops` levels, returning unique nodes with hop distance."""
        visited: dict[str, GraphSearchResult] = {}
        frontier = {node_id}
        current_hop = 0

        while frontier and current_hop < hops:
            current_hop += 1
            next_frontier: set[str] = set()
            for nid in frontier:
                edges = await self.get_edges(nid, direction="both", relation=relation)
                for edge in edges:
                    neighbour_id = (
                        edge.target_id if edge.source_id == nid else edge.source_id
                    )
                    if neighbour_id not in visited and neighbour_id != node_id:
                        node = await self.get_node(neighbour_id)
                        if node:
                            visited[neighbour_id] = GraphSearchResult(
                                node=node,
                                score=edge.confidence,
                                hops=current_hop,
                            )
                            next_frontier.add(neighbour_id)
            frontier = next_frontier

        return list(visited.values())

    async def search_nodes(
        self,
        query: str,
        *,
        node_type: Optional[str] = None,
        limit: int = 20,
    ) -> list[GraphSearchResult]:
        """
        Simple LIKE-based full-text search over label + properties.
        Good enough for v1; upgrade seam: swap in FTS5 or Tantivy later.
        """
        conn = await self._get_conn()
        pattern = f"%{query}%"

        if node_type:
            sql = (
                "SELECT * FROM nodes "
                "WHERE node_type = ? AND (label LIKE ? OR properties LIKE ?) "
                "LIMIT ?"
            )
            params = [node_type, pattern, pattern, limit]
        else:
            sql = (
                "SELECT * FROM nodes "
                "WHERE label LIKE ? OR properties LIKE ? "
                "LIMIT ?"
            )
            params = [pattern, pattern, limit]

        async with conn.execute(sql, params) as cursor:
            rows = await cursor.fetchall()

        return [
            GraphSearchResult(node=_row_to_node(r), score=1.0, hops=0)
            for r in rows
        ]
