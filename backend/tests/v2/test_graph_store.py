"""
Unit + integration tests for app.v2.storage.graph_store +
app.v2.storage.sqlite_graph_store (Build Order Step 2).

Uses a temporary SQLite file — no external services required.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest
import pytest_asyncio

from app.v2.storage.graph_store import Edge, Node
from app.v2.storage.sqlite_graph_store import SQLiteGraphStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def db_path(tmp_path: Path) -> str:
    return str(tmp_path / "test_graph.db")


@pytest_asyncio.fixture()
async def store(db_path: str):
    s = SQLiteGraphStore(db_path)
    await s.initialize()
    yield s
    await s.close()


def make_node(label: str = "Test Node", node_type: str = "Entity") -> Node:
    return Node(
        node_id=str(uuid.uuid4()),
        node_type=node_type,
        label=label,
        properties={"test": True},
    )


def make_edge(source_id: str, target_id: str, relation: str = "supports") -> Edge:
    return Edge(
        edge_id=str(uuid.uuid4()),
        source_id=source_id,
        target_id=target_id,
        relation=relation,
        probability=0.9,
        evidence_count=2,
        confidence=0.85,
    )


# ---------------------------------------------------------------------------
# Tests: Node validation (domain types)
# ---------------------------------------------------------------------------

def test_node_rejects_invalid_type():
    with pytest.raises(ValueError, match="Invalid node_type"):
        Node(node_id="x", node_type="InvalidType", label="bad")


def test_edge_rejects_invalid_relation():
    with pytest.raises(ValueError, match="Invalid relation"):
        Edge(
            edge_id="e1",
            source_id="a",
            target_id="b",
            relation="unknown_relation",
        )


def test_edge_rejects_probability_out_of_range():
    with pytest.raises(ValueError, match="probability"):
        Edge(
            edge_id="e1",
            source_id="a",
            target_id="b",
            relation="supports",
            probability=1.5,
        )


# ---------------------------------------------------------------------------
# Tests: initialize creates schema
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_initialize_creates_tables(db_path: str):
    s = SQLiteGraphStore(db_path)
    await s.initialize()

    import aiosqlite
    async with aiosqlite.connect(db_path) as conn:
        async with conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ) as cur:
            tables = {row[0] for row in await cur.fetchall()}

    assert "nodes" in tables
    assert "edges" in tables
    await s.close()


# ---------------------------------------------------------------------------
# Tests: Node CRUD
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_upsert_and_get_node(store: SQLiteGraphStore):
    node = make_node("Rust Ownership")
    stored = await store.upsert_node(node)

    assert stored.node_id == node.node_id
    assert stored.created_at is not None
    assert stored.updated_at is not None

    fetched = await store.get_node(node.node_id)
    assert fetched is not None
    assert fetched.label == "Rust Ownership"
    assert fetched.properties == {"test": True}


@pytest.mark.asyncio
async def test_upsert_node_is_idempotent(store: SQLiteGraphStore):
    node = make_node("Python GIL")
    await store.upsert_node(node)
    node.properties = {"updated": True}
    await store.upsert_node(node)

    fetched = await store.get_node(node.node_id)
    assert fetched.properties == {"updated": True}


@pytest.mark.asyncio
async def test_get_node_returns_none_for_missing(store: SQLiteGraphStore):
    result = await store.get_node("nonexistent-id")
    assert result is None


@pytest.mark.asyncio
async def test_delete_node(store: SQLiteGraphStore):
    node = make_node("ToDelete")
    await store.upsert_node(node)
    deleted = await store.delete_node(node.node_id)
    assert deleted is True
    assert await store.get_node(node.node_id) is None


@pytest.mark.asyncio
async def test_delete_node_returns_false_for_missing(store: SQLiteGraphStore):
    result = await store.delete_node("does-not-exist")
    assert result is False


# ---------------------------------------------------------------------------
# Tests: Edge CRUD
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_upsert_and_get_edge(store: SQLiteGraphStore):
    n1 = await store.upsert_node(make_node("NodeA"))
    n2 = await store.upsert_node(make_node("NodeB"))
    edge = make_edge(n1.node_id, n2.node_id)
    stored = await store.upsert_edge(edge)

    assert stored.edge_id == edge.edge_id
    assert stored.created_at is not None

    edges = await store.get_edges(n1.node_id, direction="out")
    assert len(edges) == 1
    assert edges[0].target_id == n2.node_id


@pytest.mark.asyncio
async def test_upsert_edge_updates_on_conflict(store: SQLiteGraphStore):
    n1 = await store.upsert_node(make_node("N1"))
    n2 = await store.upsert_node(make_node("N2"))
    edge = make_edge(n1.node_id, n2.node_id)
    await store.upsert_edge(edge)
    # Update probability
    edge.probability = 0.5
    await store.upsert_edge(edge)

    edges = await store.get_edges(n1.node_id, direction="out")
    assert edges[0].probability == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_get_edges_direction_filter(store: SQLiteGraphStore):
    n1 = await store.upsert_node(make_node("N1"))
    n2 = await store.upsert_node(make_node("N2"))
    n3 = await store.upsert_node(make_node("N3"))
    await store.upsert_edge(make_edge(n1.node_id, n2.node_id))
    await store.upsert_edge(make_edge(n3.node_id, n1.node_id))

    out = await store.get_edges(n1.node_id, direction="out")
    assert len(out) == 1 and out[0].target_id == n2.node_id

    in_ = await store.get_edges(n1.node_id, direction="in")
    assert len(in_) == 1 and in_[0].source_id == n3.node_id

    both = await store.get_edges(n1.node_id, direction="both")
    assert len(both) == 2


# ---------------------------------------------------------------------------
# Tests: Traversal
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_neighbors_one_hop(store: SQLiteGraphStore):
    n1 = await store.upsert_node(make_node("Root"))
    n2 = await store.upsert_node(make_node("Child"))
    await store.upsert_edge(make_edge(n1.node_id, n2.node_id))

    results = await store.neighbors(n1.node_id, hops=1)
    assert len(results) == 1
    assert results[0].node.node_id == n2.node_id
    assert results[0].hops == 1


@pytest.mark.asyncio
async def test_neighbors_two_hops(store: SQLiteGraphStore):
    n1 = await store.upsert_node(make_node("A"))
    n2 = await store.upsert_node(make_node("B"))
    n3 = await store.upsert_node(make_node("C"))
    await store.upsert_edge(make_edge(n1.node_id, n2.node_id))
    await store.upsert_edge(make_edge(n2.node_id, n3.node_id))

    results = await store.neighbors(n1.node_id, hops=2)
    ids = {r.node.node_id for r in results}
    assert n2.node_id in ids
    assert n3.node_id in ids


# ---------------------------------------------------------------------------
# Tests: Search
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_search_nodes_by_label(store: SQLiteGraphStore):
    await store.upsert_node(make_node("Rust Ownership Model"))
    await store.upsert_node(make_node("Python GIL"))
    await store.upsert_node(make_node("Rust Borrow Checker"))

    results = await store.search_nodes("Rust")
    labels = {r.node.label for r in results}
    assert "Rust Ownership Model" in labels
    assert "Rust Borrow Checker" in labels
    assert "Python GIL" not in labels


@pytest.mark.asyncio
async def test_search_nodes_type_filter(store: SQLiteGraphStore):
    await store.upsert_node(make_node("Topic A", node_type="Topic"))
    await store.upsert_node(make_node("Entity A", node_type="Entity"))

    results = await store.search_nodes("A", node_type="Topic")
    assert all(r.node.node_type == "Topic" for r in results)
    assert len(results) == 1


# ---------------------------------------------------------------------------
# Tests: Cascade delete
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_delete_node_cascades_edges(store: SQLiteGraphStore):
    n1 = await store.upsert_node(make_node("N1"))
    n2 = await store.upsert_node(make_node("N2"))
    await store.upsert_edge(make_edge(n1.node_id, n2.node_id))

    await store.delete_node(n1.node_id)
    # Edge should be gone too (CASCADE)
    edges = await store.get_edges(n2.node_id, direction="in")
    assert len(edges) == 0


# ---------------------------------------------------------------------------
# Tests: Interface compliance (GraphStore ABC)
# ---------------------------------------------------------------------------

def test_sqlite_graph_store_is_graph_store():
    from app.v2.storage.graph_store import GraphStore
    s = SQLiteGraphStore(":memory:")
    assert isinstance(s, GraphStore)
