"""Durable local-document ingestion for the v2 knowledge graph."""

from __future__ import annotations

import io
import re
import uuid
from pathlib import Path

from app.v2.agents.graph_builder import build_graph
from app.v2.agents.processor import process_sources
from app.v2.config_loader import V2Config
from app.v2.indexing.representation_program import (
    RepresentationProgram,
    load_active_representation_program,
)
from app.v2.sources.source_adapter import SourceResult
from app.v2.storage.graph_store import GraphStore, Node
from app.v2.storage.keyword_store import KeywordStore
from app.v2.storage.vector_store import VectorStore


def extract_document_text(filename: str, data: bytes) -> str:
    """Extract text from supported paper/document formats.

    PDF and DOCX readers are optional at import time so the API can still
    start when only plain-text ingestion is needed.
    """
    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md", ".markdown", ".csv", ".json", ".log"}:
        return data.decode("utf-8-sig", errors="replace")
    if suffix == ".pdf":
        from pypdf import PdfReader

        return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
    if suffix == ".docx":
        from docx import Document

        return "\n".join(paragraph.text for paragraph in Document(io.BytesIO(data)).paragraphs)
    raise ValueError("unsupported file type; use TXT, Markdown, CSV, JSON, PDF, or DOCX")


def _safe_name(filename: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name)[:180] or "document"


async def ingest_document(
    filename: str,
    data: bytes,
    *,
    graph_store: GraphStore,
    vector_store: VectorStore,
    keyword_store: KeywordStore | None = None,
    user_id: str = "",
    cfg: V2Config,
) -> dict:
    text = extract_document_text(filename, data).strip()
    if not text:
        raise ValueError("document contains no extractable text")

    document_id = str(uuid.uuid4())
    safe_name = _safe_name(filename)
    raw_dir = Path(cfg.storage.raw_docs_path)
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{document_id}_{safe_name}"
    raw_path.write_bytes(data)

    source_url = f"local://{document_id}"
    await graph_store.upsert_node(Node(
        node_id=f"source_{document_id}",
        node_type="Source",
        label=safe_name,
        properties={
            "document_id": document_id,
            "filename": safe_name,
            "source_type": "document",
            "source_url": source_url,
            "raw_path": str(raw_path),
            "content_length": len(text),
            **({"user_id": user_id} if user_id else {}),
        },
    ))

    source = SourceResult(
        url=source_url,
        title=safe_name,
        snippet=text[:1000],
        full_text=text,
        source_type="document",
        metadata={"filename": safe_name, "document_id": document_id, "topic": safe_name, **({"user_id": user_id} if user_id else {})},
    )
    rep_cfg = await load_active_representation_program(cfg.storage.sqlite_path)
    program = RepresentationProgram(rep_cfg)
    chunks = await process_sources([source], [], topic=safe_name, cfg=cfg)
    graph_result = await build_graph(
        chunks,
        graph_store=graph_store,
        vector_store=vector_store,
        keyword_store=keyword_store,
        representation_program=program,
        user_id=user_id,
        cfg=cfg,
    )
    return {
        "document_id": document_id,
        "filename": safe_name,
        "characters": len(text),
        "chunks_indexed": graph_result.chunks_indexed,
        "nodes_added": graph_result.nodes_added + 1,
        "edges_added": graph_result.edges_added,
    }


async def list_documents(graph_store: GraphStore) -> list[dict]:
    results = await graph_store.search_nodes("", node_type="Source", limit=100)
    documents = [result.node.properties | {"document_id": result.node.properties.get("document_id"), "filename": result.node.label} for result in results]
    return sorted(documents, key=lambda item: item.get("filename", "").lower())
