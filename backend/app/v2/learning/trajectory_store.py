"""
TraceMind v2 — Off-Policy Trajectory Buffer (OAPL, arXiv:2602.19362).

Logs retrieval & generation trajectories asynchronously in SQLite so lagged
inference episodes (evidence IDs, channel contributions, groundedness reward,
OAPL advantage, and explicit user feedback) can be audited and used for offline
RRF / reranker calibration without on-policy engine coupling.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import aiosqlite


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


@dataclass
class TrajectoryRecord:
    trajectory_id: str = field(default_factory=lambda: f"traj_{uuid.uuid4().hex[:12]}")
    user_id: str = ""
    conversation_id: str = ""
    query: str = ""
    route: str = "chat"
    channels: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    selected_answer: str = ""
    groundedness_reward: float = 0.0
    advantage: float = 0.0
    user_feedback: int = 0          # -1 | 0 | +1
    policy_version: str = "v2_oapl_1"
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_now_iso)


class SQLiteTrajectoryStore:
    """Async SQLite store for OAPL off-policy trajectories."""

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
            CREATE TABLE IF NOT EXISTS trajectories (
                trajectory_id       TEXT PRIMARY KEY,
                user_id             TEXT NOT NULL DEFAULT '',
                conversation_id     TEXT NOT NULL DEFAULT '',
                query               TEXT NOT NULL,
                route               TEXT NOT NULL,
                channels_json       TEXT NOT NULL DEFAULT '[]',
                evidence_ids_json   TEXT NOT NULL DEFAULT '[]',
                selected_answer     TEXT NOT NULL DEFAULT '',
                groundedness_reward REAL NOT NULL DEFAULT 0.0,
                advantage           REAL NOT NULL DEFAULT 0.0,
                user_feedback       INTEGER NOT NULL DEFAULT 0,
                policy_version      TEXT NOT NULL DEFAULT 'v2_oapl_1',
                metadata_json       TEXT NOT NULL DEFAULT '{}',
                created_at          TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_traj_user ON trajectories(user_id);
            CREATE INDEX IF NOT EXISTS idx_traj_created ON trajectories(created_at);
        """)
        await conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def log_trajectory(self, rec: TrajectoryRecord) -> TrajectoryRecord:
        conn = await self._get_conn()
        await conn.execute(
            """
            INSERT INTO trajectories (
                trajectory_id, user_id, conversation_id, query, route,
                channels_json, evidence_ids_json, selected_answer,
                groundedness_reward, advantage, user_feedback,
                policy_version, metadata_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(trajectory_id) DO UPDATE SET
                groundedness_reward = excluded.groundedness_reward,
                advantage           = excluded.advantage,
                user_feedback       = excluded.user_feedback,
                metadata_json       = excluded.metadata_json
            """,
            (
                rec.trajectory_id,
                rec.user_id,
                rec.conversation_id,
                rec.query,
                rec.route,
                json.dumps(rec.channels),
                json.dumps(rec.evidence_ids),
                rec.selected_answer[:4000],
                float(rec.groundedness_reward),
                float(rec.advantage),
                int(rec.user_feedback),
                rec.policy_version,
                json.dumps(rec.metadata),
                rec.created_at,
            ),
        )
        await conn.commit()
        return rec

    async def record_feedback(self, trajectory_id: str, feedback: int) -> bool:
        conn = await self._get_conn()
        bounded = max(-1, min(1, int(feedback)))
        async with conn.execute(
            "UPDATE trajectories SET user_feedback = ? WHERE trajectory_id = ?",
            (bounded, trajectory_id),
        ) as cur:
            updated = cur.rowcount > 0
        await conn.commit()
        return updated

    async def list_trajectories(self, *, limit: int = 200) -> list[TrajectoryRecord]:
        conn = await self._get_conn()
        async with conn.execute(
            "SELECT * FROM trajectories ORDER BY created_at DESC LIMIT ?",
            (max(1, limit),),
        ) as cur:
            rows = await cur.fetchall()
        return [
            TrajectoryRecord(
                trajectory_id=r["trajectory_id"],
                user_id=r["user_id"],
                conversation_id=r["conversation_id"],
                query=r["query"],
                route=r["route"],
                channels=json.loads(r["channels_json"] or "[]"),
                evidence_ids=json.loads(r["evidence_ids_json"] or "[]"),
                selected_answer=r["selected_answer"],
                groundedness_reward=float(r["groundedness_reward"]),
                advantage=float(r["advantage"]),
                user_feedback=int(r["user_feedback"]),
                policy_version=r["policy_version"],
                metadata=json.loads(r["metadata_json"] or "{}"),
                created_at=r["created_at"],
            )
            for r in rows
        ]
