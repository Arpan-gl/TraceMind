from pathlib import Path

import pytest

from app.v2.config_loader import _build_v2_config
from app.v2.document_ingestion import (
    extract_document_text,
    ingest_document,
    list_documents,
)
from app.v2.storage.sqlite_graph_store import SQLiteGraphStore
from app.v2.storage.vector_store import VectorStore


class MemoryVectorStore(VectorStore):
    def __init__(self):
        self.documents = {}

    async def upsert(self, documents):
        self.documents.update({document.doc_id: document for document in documents})

    async def search(self, query, *, n_results=10, filter_metadata=None):
        return []

    async def delete(self, doc_ids):
        for doc_id in doc_ids:
            self.documents.pop(doc_id, None)

    async def count(self):
        return len(self.documents)

    async def initialize(self):
        return None

    async def close(self):
        return None


def make_config(tmp_path: Path):
    return _build_v2_config({
        "llm": {"default_model": "default", "cheap_model": "cheap"},
        "stt": {"model": "stt"},
        "storage": {
            "sqlite_path": str(tmp_path / "graph.db"),
            "raw_docs_path": str(tmp_path / "raw"),
            "chroma_path": str(tmp_path / "chroma"),
        },
    })


def test_extract_plain_text_and_reject_unknown():
    assert extract_document_text("notes.md", b"hello\nworld") == "hello\nworld"
    with pytest.raises(ValueError):
        extract_document_text("notes.exe", b"no")


@pytest.mark.asyncio
async def test_document_is_persisted_and_indexed(tmp_path):
    cfg = make_config(tmp_path)
    graph = SQLiteGraphStore(cfg.storage.sqlite_path)
    vector = MemoryVectorStore()
    await graph.initialize()

    result = await ingest_document(
        "paper.md",
        b"Rust ownership prevents data races. This paper discusses memory safety.",
        graph_store=graph,
        vector_store=vector,
        cfg=cfg,
    )

    assert result["chunks_indexed"] == 1
    assert await vector.count() == 1
    documents = await list_documents(graph)
    assert documents[0]["filename"] == "paper.md"
    source_nodes = await graph.search_nodes("paper.md", node_type="Source")
    assert len(source_nodes) == 1
    assert Path(source_nodes[0].node.properties["raw_path"]).is_file()
    await graph.close()
