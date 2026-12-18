"""
TraceMind v2 — FastAPI Application (ARCHITECTURE.md §4, Step 15)

Endpoints:
  POST /v2/query       — text query → OrchestratorResult (JSON)
  POST /v2/voice       — audio upload → transcript + answer + optional TTS audio
  GET  /v2/health      — health check
  GET  /v2/report/{id} — retrieve a stored report (MVP: last report in memory)
  WS   /v2/ws          — WebSocket: streaming text query (streams answer tokens)

Storage:
  GraphStore  → SQLiteGraphStore
  VectorStore → ChromaVectorStore
Both initialised from V2Config at startup (lifespan dependency).
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.v2.config_loader import get_v2_config
from app.v2.document_ingestion import ingest_document, list_documents
from app.v2.orchestrator import OrchestratorResult, run_research
from app.v2.storage.graph_store import GraphStore
from app.v2.storage.vector_store import VectorStore
from app.v2.voice_pipeline import voice_query

logger = logging.getLogger(__name__)

# In-memory store of the last N reports (MVP — replace with SQLite in v2+)
_report_cache: dict[str, dict] = {}
_REPORT_CACHE_SIZE = 50


# ---------------------------------------------------------------------------
# App lifecycle (startup / shutdown)
# ---------------------------------------------------------------------------

class _AppState:
    graph_store: GraphStore
    vector_store: VectorStore
    cfg: Any


_state = _AppState()
_state_lock = asyncio.Lock()


async def _ensure_state() -> None:
    """Lazily initialise storage when this app is mounted under another app."""
    if hasattr(_state, "graph_store") and hasattr(_state, "vector_store") and hasattr(_state, "cfg"):
        return
    async with _state_lock:
        if hasattr(_state, "graph_store") and hasattr(_state, "vector_store") and hasattr(_state, "cfg"):
            return
        cfg = get_v2_config()
        from app.v2.storage.sqlite_graph_store import SQLiteGraphStore
        from app.v2.storage.chroma_vector_store import ChromaVectorStore
        graph_store = SQLiteGraphStore(cfg.storage.sqlite_path)
        await graph_store.initialize()
        vector_store = ChromaVectorStore(
            cfg.storage.chroma_path,
            cfg.storage.chroma_collection,
            host=cfg.storage.chroma_host,
            port=cfg.storage.chroma_port,
        )
        await vector_store.initialize()
        _state.cfg = cfg
        _state.graph_store = graph_store
        _state.vector_store = vector_store
        if not cfg.openrouter_api_key and not cfg.groq_api_key:
            logger.warning("No LLM API keys configured (OPENROUTER_API_KEY / GROQ_API_KEY)")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise storage backends on startup, close on shutdown."""
    cfg = get_v2_config()
    _state.cfg = cfg

    # Lazy import to avoid circular imports at module load
    from app.v2.storage.sqlite_graph_store import SQLiteGraphStore
    from app.v2.storage.chroma_vector_store import ChromaVectorStore

    gs = SQLiteGraphStore(cfg.storage.sqlite_path)
    await gs.initialize()
    _state.graph_store = gs

    vs = ChromaVectorStore(
        cfg.storage.chroma_path,
        cfg.storage.chroma_collection,
        host=cfg.storage.chroma_host,
        port=cfg.storage.chroma_port,
    )
    await vs.initialize()
    _state.vector_store = vs

    logger.info("TraceMind v2 API ready. sqlite=%s chroma=%s",
                cfg.storage.sqlite_path, cfg.storage.chroma_path)
    yield

    # Shutdown — SQLite and Chroma don't need explicit close in this stack
    logger.info("TraceMind v2 API shutdown.")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="TraceMind v2 API",
    version="2.0.0",
    description="Deep Research + Voice AI API",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str
    history: list[dict] = []


class QueryResponse(BaseModel):
    route: str
    answer: Optional[str] = None          # chat route
    question: Optional[str] = None        # clarification route
    report_id: Optional[str] = None       # research route
    report_title: Optional[str] = None
    executive_summary: Optional[str] = None
    key_findings: list[str] = []
    markdown: Optional[str] = None
    sources_found: int = 0
    chunks_indexed: int = 0
    revision_rounds: int = 0
    generated_at: str = ""


class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: str
    openrouter_configured: bool = False
    groq_configured: bool = False


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    characters: int | None = None
    chunks_indexed: int | None = None
    nodes_added: int | None = None
    edges_added: int | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _orchestrator_to_response(result: OrchestratorResult) -> QueryResponse:
    """Convert OrchestratorResult to the API response schema."""
    resp = QueryResponse(
        route=result.route,
        sources_found=result.sources_found,
        chunks_indexed=result.chunks_indexed,
        revision_rounds=result.revision_rounds,
        generated_at=datetime.now(tz=timezone.utc).isoformat(),
    )

    if result.route == "chat" and result.chat_result:
        resp.answer = result.chat_result.answer

    elif result.route == "clarification":
        resp.question = result.clarification_question

    elif result.route == "research" and result.report:
        report = result.report
        report_id = f"report_{len(_report_cache) + 1}"
        _report_cache[report_id] = {
            "report": report,
            "markdown": report.markdown,
        }
        # Trim cache
        if len(_report_cache) > _REPORT_CACHE_SIZE:
            oldest = next(iter(_report_cache))
            del _report_cache[oldest]

        resp.report_id = report_id
        resp.report_title = report.title
        resp.executive_summary = report.executive_summary
        resp.key_findings = report.key_findings
        resp.markdown = report.markdown

    return resp


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/v2/health", response_model=HealthResponse)
async def health():
    await _ensure_state()
    return HealthResponse(
        status="ok",
        version="2.0.0",
        timestamp=datetime.now(tz=timezone.utc).isoformat(),
        openrouter_configured=bool(_state.cfg.openrouter_api_key),
        groq_configured=bool(_state.cfg.groq_api_key),
    )


@app.post("/v2/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    """
    Submit a text query. Returns a research report, a chat answer, or a
    clarification question depending on the intent of the query.
    """
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query must not be empty")

    await _ensure_state()

    try:
        result = await run_research(
            req.query,
            history=req.history,
            graph_store=_state.graph_store,
            vector_store=_state.vector_store,
            cfg=_state.cfg,
        )
    except Exception as exc:
        logger.error("Orchestrator error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))

    return _orchestrator_to_response(result)


@app.post("/v2/voice")
async def voice(
    audio: UploadFile = File(...),
    history_json: str = Form(default="[]"),
):
    """
    Upload an audio file. Returns:
      - transcript: the transcribed text
      - response_text: the answer / clarification
      - audio (optional): TTS mp3 bytes as Base64 if available
    """
    import json
    import base64

    try:
        history = json.loads(history_json)
    except Exception:
        history = []

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="audio file is empty")

    await _ensure_state()

    try:
        transcript, tts = await voice_query(
            audio_bytes,
            history=history,
            graph_store=_state.graph_store,
            vector_store=_state.vector_store,
            cfg=_state.cfg,
        )
    except Exception as exc:
        logger.error("Voice pipeline error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))

    audio_b64 = base64.b64encode(tts.audio_bytes).decode() if tts.audio_bytes else None
    return JSONResponse({
        "transcript": transcript,
        "response_text": tts.text,
        "audio_base64": audio_b64,
        "audio_format": tts.format if tts.audio_bytes else None,
    })


@app.get("/v2/documents")
async def documents():
    """List durable local documents already represented in the graph."""
    await _ensure_state()
    return await list_documents(_state.graph_store)


@app.post("/v2/documents", response_model=DocumentResponse)
async def upload_document(file: UploadFile = File(...)):
    """Persist and index a paper/document/text file in GraphRAG storage."""
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="document is empty")
    await _ensure_state()
    try:
        return await ingest_document(
            file.filename or "document.txt",
            data,
            graph_store=_state.graph_store,
            vector_store=_state.vector_store,
            cfg=_state.cfg,
        )
    except (ValueError, ImportError) as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc


@app.get("/v2/report/{report_id}")
async def get_report(report_id: str):
    """Retrieve a previously generated research report by ID."""
    if report_id not in _report_cache:
        raise HTTPException(status_code=404, detail="Report not found")
    entry = _report_cache[report_id]
    report = entry["report"]
    return {
        "report_id": report_id,
        "title": report.title,
        "topic": report.topic,
        "executive_summary": report.executive_summary,
        "key_findings": report.key_findings,
        "sections": [{"heading": s.heading, "content": s.content} for s in report.sections],
        "references": [{"url": r.url, "title": r.title, "source_type": r.source_type} for r in report.references],
        "markdown": entry["markdown"],
        "generated_at": report.generated_at,
    }


@app.websocket("/v2/ws")
async def websocket_query(websocket: WebSocket):
    """
    WebSocket endpoint for streaming queries.

    Protocol:
      Client sends: {"query": "<text>", "history": [...]}
      Server sends: multiple {"type": "progress", "message": "..."} frames
                    then a final {"type": "result", "data": <QueryResponse>}
      Server sends: {"type": "error", "message": "..."} on failure
    """
    import json

    await websocket.accept()
    try:
        raw = await websocket.receive_text()
        payload = json.loads(raw)
        query_text = payload.get("query", "").strip()
        history = payload.get("history", [])

        if not query_text:
            await websocket.send_json({"type": "error", "message": "query is empty"})
            return

        await websocket.send_json({"type": "progress", "message": "Routing query..."})

        result = await run_research(
            query_text,
            history=history,
            graph_store=_state.graph_store,
            vector_store=_state.vector_store,
            cfg=_state.cfg,
        )

        await websocket.send_json({"type": "progress", "message": "Done."})

        response = _orchestrator_to_response(result)
        await websocket.send_json({"type": "result", "data": response.model_dump()})

    except Exception as exc:
        logger.error("WebSocket error: %s", exc)
        try:
            await websocket.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass
