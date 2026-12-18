"""
TraceMind v2 — Graph Builder (Agent #8, AGENTS.md §8)

Input:  list[ProcessedChunk] from the Processing Pipeline
Output: (nodes_added: int, edges_added: int) — side-effects in GraphStore + VectorStore

Responsibilities:
  1. For each chunk: upsert one Node per entity (type=entity.entity_type)
  2. Upsert Edge for each relation between entity nodes
  3. Upsert chunk text into VectorStore with node_id + source metadata
  4. Link chunk → source entity nodes (PART_OF edges)
  5. Returns counts of nodes and edges written (for telemetry / EVAL logging)

Design:
  - All writes go through the GraphStore + VectorStore interfaces (never
    directly to SQLite/Chroma) — required by ARCHITECTURE.md §5.
  - Entity dedup: uses (label, type) as natural key — if a node with the same
    label already exists, upsert merges properties (GraphStore.upsert_node
    is idempotent by source_id).
  - Concurrency: batch writes to both stores; GraphStore upserts are awaited
    sequentially (SQLite WAL is single-writer); VectorStore upsert accepts
    a batch (Chroma batch efficient).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from app.v2.agents.processor import ProcessedChunk
from app.v2.config_loader import V2Config, get_v2_config
from app.v2.indexing.representation_program import RepresentationProgram
from app.v2.storage.graph_store import Edge, GraphStore, Node
from app.v2.storage.keyword_store import KeywordDocument, KeywordStore
from app.v2.storage.vector_store import VectorDocument, VectorStore

logger = logging.getLogger(__name__)

# Prefix for entity node IDs (avoids collision with other node types)
_ENTITY_PREFIX = "ent"
# Prefix for chunk document IDs in VectorStore
_CHUNK_PREFIX = "chunk"


# ---------------------------------------------------------------------------
# Output type
# ---------------------------------------------------------------------------

@dataclass
class GraphBuildResult:
    nodes_added: int
    edges_added: int
    chunks_indexed: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _entity_node_id(label: str, entity_type: str) -> str:
    """Stable node ID from label + type (lowercased, no spaces)."""
    key = f"{entity_type}:{label}".lower().replace(" ", "_")
    # Use a deterministic short hash so IDs are DB-friendly
    import hashlib
    return f"{_ENTITY_PREFIX}_{hashlib.md5(key.encode()).hexdigest()[:12]}"


def _chunk_doc_id(chunk_id: str) -> str:
    return f"{_CHUNK_PREFIX}_{chunk_id}"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def build_graph(
    chunks: list[ProcessedChunk],
    *,
    graph_store: GraphStore,
    vector_store: VectorStore,
    keyword_store: Optional[KeywordStore] = None,
    representation_program: Optional[RepresentationProgram] = None,
    user_id: str = "",
    cfg: Optional[V2Config] = None,
) -> GraphBuildResult:
    """
    Ingest all ProcessedChunks into GraphStore + VectorStore.

    For each chunk:
      - Upsert an Entity Node for each extracted entity
      - Upsert an Edge for each extracted relation
      - Upsert a Chunk→Entity PART_OF edge (links text to knowledge graph)
      - Upsert the chunk text into VectorStore (for retrieval in chat)

    Failure mode: individual upsert failures are logged and skipped;
    the function never raises (pipeline must continue to wiki generation).
    """
    if cfg is None:
        cfg = get_v2_config()

    nodes_added = 0
    edges_added = 0
    vector_docs: list[VectorDocument] = []
    keyword_docs: list[KeywordDocument] = []
    program = representation_program or RepresentationProgram()

    for chunk in chunks:
        # Collect entity node IDs for edge creation
        entity_node_ids: dict[str, str] = {}  # label → node_id

        # ---------------------------------------------------------------
        # 1. Upsert entity nodes
        # ---------------------------------------------------------------
        for entity in chunk.entities:
            if not entity.label:
                continue
            node_id = _entity_node_id(entity.label, entity.entity_type)
            entity_node_ids[entity.label] = node_id
            node = Node(
                node_id=node_id,
                node_type=entity.entity_type,
                label=entity.label,
                properties={
                    "confidence": entity.confidence,
                    "source_url": chunk.source_url,
                    "topic": chunk.metadata.get("topic", ""),
                    **({"user_id": user_id} if user_id else {}),
                },
            )
            try:
                await graph_store.upsert_node(node)
                nodes_added += 1
            except Exception as exc:
                logger.error("GraphBuilder: upsert_node failed for %r: %s", entity.label, exc)

        # ---------------------------------------------------------------
        # 2. Upsert relation edges
        # ---------------------------------------------------------------
        for relation in chunk.relations:
            src_id = entity_node_ids.get(relation.source_label)
            tgt_id = entity_node_ids.get(relation.target_label)
            if not src_id or not tgt_id:
                continue
            import hashlib as _hashlib
            edge_id = "edge_" + _hashlib.md5(
                f"{src_id}:{relation.relation_type}:{tgt_id}".encode()
            ).hexdigest()[:12]
            edge = Edge(
                edge_id=edge_id,
                source_id=src_id,
                target_id=tgt_id,
                relation=relation.relation_type,
                probability=relation.confidence,
                properties={"source_url": chunk.source_url},
            )
            try:
                await graph_store.upsert_edge(edge)
                edges_added += 1
            except Exception as exc:
                logger.error(
                    "GraphBuilder: upsert_edge failed %r→%r: %s",
                    relation.source_label, relation.target_label, exc,
                )

        # ---------------------------------------------------------------
        # 3. Prepare VectorStore document
        # ---------------------------------------------------------------
        # Build rich metadata for retrieval (node_id links chunk → top entity)
        top_entity_node_id = (
            list(entity_node_ids.values())[0]
            if entity_node_ids else ""
        )
        doc_id = _chunk_doc_id(chunk.chunk_id)
        topic = str(chunk.metadata.get("topic", ""))
        source_title = str(chunk.metadata.get("source_title", ""))
        rep_list = program.transform_document(
            chunk.text,
            title=source_title,
            topic=topic,
            source_type=chunk.source_type,
            source_url=chunk.source_url,
            metadata=chunk.metadata,
        )
        rep_chunk = rep_list[0] if rep_list else None
        rep_text = rep_chunk.represented_text if rep_chunk else chunk.text
        keywords = rep_chunk.keywords if rep_chunk else ""
        doc_meta = {
            "source_url": chunk.source_url,
            "source_type": chunk.source_type,
            "source_title": source_title,
            "topic": topic,
            "node_id": top_entity_node_id,
            "chunk_index": str(chunk.chunk_index),
        }
        if user_id:
            doc_meta["user_id"] = user_id

        vector_docs.append(VectorDocument(
            doc_id=doc_id,
            text=rep_text,
            metadata=doc_meta,
        ))
        keyword_docs.append(KeywordDocument(
            doc_id=doc_id,
            text=rep_text,
            title=source_title,
            topic=topic,
            keywords=keywords,
            metadata=doc_meta,
        ))

    # ---------------------------------------------------------------
    # 4. Batch upsert into VectorStore and KeywordStore (BM25)
    # ---------------------------------------------------------------
    chunks_indexed = 0
    if vector_docs:
        try:
            await vector_store.upsert(vector_docs)
            chunks_indexed = len(vector_docs)
        except Exception as exc:
            logger.error("GraphBuilder: VectorStore batch upsert failed: %s", exc)

    if keyword_docs and keyword_store is not None:
        try:
            await keyword_store.upsert(keyword_docs)
            chunks_indexed = max(chunks_indexed, len(keyword_docs))
        except Exception as exc:
            logger.error("GraphBuilder: KeywordStore batch upsert failed: %s", exc)

    logger.info(
        "GraphBuilder: %d nodes, %d edges, %d chunks indexed",
        nodes_added, edges_added, chunks_indexed,
    )
    return GraphBuildResult(
        nodes_added=nodes_added,
        edges_added=edges_added,
        chunks_indexed=chunks_indexed,
    )
