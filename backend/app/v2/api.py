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

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.v2.config_loader import get_v2_config
from app.v2.document_ingestion import ingest_document, list_documents
from app.v2.indexing.autoindex_optimizer import (
    CorpusDocument,
    ValidationExample,
    run_autoindex_loop,
)
from app.v2.indexing.representation_program import load_active_representation_program
from app.v2.learning.trajectory_store import SQLiteTrajectoryStore
from app.v2.memory.study_memory import StudyMemoryIngestor
from app.v2.orchestrator import OrchestratorResult, run_research
from app.v2.storage.bm25_store import SQLiteBM25Store
from app.v2.storage.graph_store import GraphStore
from app.v2.storage.keyword_store import KeywordStore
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
    keyword_store: KeywordStore
    trajectory_store: SQLiteTrajectoryStore
    cfg: Any


_state = _AppState()
_state_lock = asyncio.Lock()


def _extract_optional_user_id(authorization: Optional[str]) -> str:
    """Decode Bearer JWT subject if present; return '' on anonymous/invalid callers."""
    if not authorization or not authorization.startswith("Bearer "):
        return ""
    token = authorization.removeprefix("Bearer ").strip()
    if not token:
        return ""
    try:
        from jose import jwt

        from app.core.config import get_settings

        settings = get_settings()
        payload = jwt.decode(token, settings.jwt_secret, algorithms=["HS256"])
        return str(payload.get("sub") or "")
    except Exception:
        return ""


async def _persist_chat_pair(
    conversation_id: str,
    user_id: str,
    user_query: str,
    assistant_answer: str,
) -> None:
    """Optionally persist v2 Study Graph chat turns into PostgreSQL conversation history."""
    if not conversation_id or not user_id or not assistant_answer.strip():
        return
    try:
        from uuid import UUID

        from sqlalchemy import select

        from app.core.db import async_session_factory
        from app.models.conversation import Conversation
        from app.models.enums import MessageRole
        from app.models.message import Message

        conv_uuid = UUID(conversation_id)
        user_uuid = UUID(user_id)
        async with async_session_factory() as session:
            conv = await session.scalar(
                select(Conversation).where(
                    Conversation.id == conv_uuid,
                    Conversation.user_id == user_uuid,
                    Conversation.is_deleted.is_(False),
                )
            )
            if conv is None:
                return
            session.add(Message(
                conversation_id=conv_uuid,
                role=MessageRole.user,
                content=user_query,
                token_count=max(1, len(user_query) // 4),
            ))
            session.add(Message(
                conversation_id=conv_uuid,
                role=MessageRole.assistant,
                content=assistant_answer,
                token_count=max(1, len(assistant_answer) // 4),
            ))
            await session.commit()
    except Exception as exc:
        logger.debug("Optional PostgreSQL message persist skipped: %s", exc)


async def _ensure_state() -> None:
    """Lazily initialise storage when this app is mounted under another app."""
    if hasattr(_state, "graph_store") and hasattr(_state, "vector_store") and hasattr(_state, "cfg"):
        return
    async with _state_lock:
        if hasattr(_state, "graph_store") and hasattr(_state, "vector_store") and hasattr(_state, "cfg"):
            return
        cfg = get_v2_config()
        from app.v2.storage.chroma_vector_store import ChromaVectorStore
        from app.v2.storage.sqlite_graph_store import SQLiteGraphStore
        graph_store = SQLiteGraphStore(cfg.storage.sqlite_path)
        await graph_store.initialize()
        vector_store = ChromaVectorStore(
            cfg.storage.chroma_path,
            cfg.storage.chroma_collection,
            host=cfg.storage.chroma_host,
            port=cfg.storage.chroma_port,
        )
        await vector_store.initialize()
        keyword_store = SQLiteBM25Store(cfg.storage.sqlite_path)
        await keyword_store.initialize()
        trajectory_store = SQLiteTrajectoryStore(cfg.storage.sqlite_path)
        await trajectory_store.initialize()
        _state.cfg = cfg
        _state.graph_store = graph_store
        _state.vector_store = vector_store
        _state.keyword_store = keyword_store
        _state.trajectory_store = trajectory_store
        if not cfg.openrouter_api_key and not cfg.groq_api_key:
            logger.warning("No LLM API keys configured (OPENROUTER_API_KEY / GROQ_API_KEY)")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise storage backends on startup, close on shutdown."""
    cfg = get_v2_config()
    _state.cfg = cfg

    # Lazy import to avoid circular imports at module load
    from app.v2.storage.chroma_vector_store import ChromaVectorStore
    from app.v2.storage.sqlite_graph_store import SQLiteGraphStore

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

    ks = SQLiteBM25Store(cfg.storage.sqlite_path)
    await ks.initialize()
    _state.keyword_store = ks

    ts = SQLiteTrajectoryStore(cfg.storage.sqlite_path)
    await ts.initialize()
    _state.trajectory_store = ts

    logger.info("TraceMind v2 API ready. sqlite=%s chroma=%s",
                cfg.storage.sqlite_path, cfg.storage.chroma_path)
    yield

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
    conversation_id: Optional[str] = None
    persist_messages: bool = False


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
    trajectory_id: str = ""
    studied_topic: str = ""
    sources_used: list[str] = []
    evidence_channels: dict[str, int] = {}
    sufficiency_confidence: float = 0.0
    karl_steps: int = 0
    oapl_advantage: float = 0.0


class FeedbackRequest(BaseModel):
    trajectory_id: str
    feedback: int  # -1 | 0 | 1


class StudyIngestRequest(BaseModel):
    user_query: str
    assistant_answer: str
    conversation_id: Optional[str] = None
    topic_hint: str = ""


class AutoIndexOptimizeRequest(BaseModel):
    corpus: list[dict[str, str]]
    validation_queries: list[dict[str, Any]]
    max_iterations: int = 2
    top_k: int = 10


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
        trajectory_id=getattr(result, "trajectory_id", "") or "",
        studied_topic=getattr(result, "studied_topic", "") or "",
        sources_used=list(getattr(result, "sources_used", []) or []),
        evidence_channels=dict(getattr(result, "evidence_channels", {}) or {}),
        sufficiency_confidence=float(getattr(result, "sufficiency_confidence", 0.0) or 0.0),
        karl_steps=int(getattr(result, "karl_steps", 0) or 0),
        oapl_advantage=float(getattr(result, "oapl_advantage", 0.0) or 0.0),
    )

    if result.route == "chat" and result.chat_result:
        resp.answer = result.chat_result.answer
        if not resp.sources_used and getattr(result.chat_result, "sources_used", None):
            resp.sources_used = list(result.chat_result.sources_used)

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
async def query(
    req: QueryRequest,
    authorization: Optional[str] = Header(default=None),
):
    """
    Submit a text query. Uses the 11-stage hybrid retrieval + sufficiency gate +
    KARL + OAPL + Study Memory pipeline when keyword_store is active.
    """
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query must not be empty")

    await _ensure_state()
    user_id = _extract_optional_user_id(authorization)
    keyword_store = getattr(_state, "keyword_store", None)
    trajectory_store = getattr(_state, "trajectory_store", None)

    kwargs: dict[str, Any] = {
        "history": req.history,
        "graph_store": _state.graph_store,
        "vector_store": _state.vector_store,
        "cfg": _state.cfg,
    }
    if keyword_store is not None:
        kwargs["keyword_store"] = keyword_store
    if trajectory_store is not None:
        kwargs["trajectory_store"] = trajectory_store
    if user_id:
        kwargs["user_id"] = user_id
    if req.conversation_id:
        kwargs["conversation_id"] = req.conversation_id

    try:
        result = await run_research(req.query, **kwargs)
    except Exception as exc:
        logger.error("Orchestrator error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))

    resp = _orchestrator_to_response(result)
    if req.persist_messages and req.conversation_id and user_id:
        assistant_text = resp.answer or resp.executive_summary or resp.markdown or resp.question or ""
        await _persist_chat_pair(req.conversation_id, user_id, req.query, assistant_text)
    return resp


@app.post("/v2/voice")
async def voice(
    audio: UploadFile = File(...),
    history_json: str = Form(default="[]"),
    authorization: Optional[str] = Header(default=None),
):
    """
    Upload an audio file. Returns:
      - transcript: the transcribed text
      - response_text: the answer / clarification
      - audio (optional): TTS mp3 bytes as Base64 if available
    """
    import base64
    import json

    try:
        history = json.loads(history_json)
    except Exception:
        history = []

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="audio file is empty")

    await _ensure_state()
    user_id = _extract_optional_user_id(authorization)
    keyword_store = getattr(_state, "keyword_store", None)
    trajectory_store = getattr(_state, "trajectory_store", None)

    voice_kwargs: dict[str, Any] = {
        "history": history,
        "graph_store": _state.graph_store,
        "vector_store": _state.vector_store,
        "cfg": _state.cfg,
    }
    if keyword_store is not None:
        voice_kwargs["keyword_store"] = keyword_store
    if trajectory_store is not None:
        voice_kwargs["trajectory_store"] = trajectory_store
    if user_id:
        voice_kwargs["user_id"] = user_id

    try:
        transcript, tts = await voice_query(audio_bytes, **voice_kwargs)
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
async def upload_document(
    file: UploadFile = File(...),
    authorization: Optional[str] = Header(default=None),
):
    """Persist and index a paper/document/text file in GraphRAG + BM25 storage."""
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="document is empty")
    await _ensure_state()
    user_id = _extract_optional_user_id(authorization)
    keyword_store = getattr(_state, "keyword_store", None)
    try:
        return await ingest_document(
            file.filename or "document.txt",
            data,
            graph_store=_state.graph_store,
            vector_store=_state.vector_store,
            keyword_store=keyword_store,
            user_id=user_id,
            cfg=_state.cfg,
        )
    except (ValueError, ImportError) as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc


@app.get("/v2/graph/topics")
async def list_studied_topics(authorization: Optional[str] = Header(default=None)):
    """List persistent Topic nodes studied across all user conversations."""
    await _ensure_state()
    user_id = _extract_optional_user_id(authorization)
    results = await _state.graph_store.search_nodes("", node_type="Topic", limit=50)
    topics: list[dict[str, Any]] = []
    for res in results:
        props = res.node.properties or {}
        node_user = str(props.get("user_id", "")).strip()
        if user_id and node_user and node_user != user_id:
            continue
        topics.append({
            "node_id": res.node.node_id,
            "topic": res.node.label,
            "summary": props.get("summary", ""),
            "source_type": props.get("source_type", "study_chat"),
            "conversation_id": props.get("conversation_id", ""),
            "updated_at": res.node.updated_at.isoformat() if res.node.updated_at else "",
        })
    topics.sort(key=lambda t: t["updated_at"], reverse=True)
    return topics


@app.post("/v2/study/ingest")
async def study_ingest(
    req: StudyIngestRequest,
    authorization: Optional[str] = Header(default=None),
):
    """Explicitly ingest a studied Q&A exchange into Graph + Vector + BM25."""
    await _ensure_state()
    user_id = _extract_optional_user_id(authorization)
    res = await StudyMemoryIngestor.ingest_study_turn(
        user_query=req.user_query,
        assistant_answer=req.assistant_answer,
        graph_store=_state.graph_store,
        vector_store=_state.vector_store,
        keyword_store=getattr(_state, "keyword_store", None),
        user_id=user_id,
        conversation_id=req.conversation_id or "",
        topic_hint=req.topic_hint,
        cfg=_state.cfg,
    )
    return {
        "skipped": res.skipped,
        "topic": res.topic,
        "nodes_added": res.nodes_added,
        "edges_added": res.edges_added,
        "chunks_indexed": res.chunks_indexed,
        "entities": res.entities,
    }


@app.post("/v2/feedback")
async def submit_feedback(req: FeedbackRequest):
    """Record explicit user feedback (-1/0/+1) on an OAPL trajectory."""
    await _ensure_state()
    ts = getattr(_state, "trajectory_store", None)
    if ts is None:
        raise HTTPException(status_code=503, detail="trajectory store not initialized")
    ok = await ts.record_feedback(req.trajectory_id, req.feedback)
    if not ok:
        raise HTTPException(status_code=404, detail="trajectory not found")
    return {"status": "recorded", "trajectory_id": req.trajectory_id, "feedback": max(-1, min(1, req.feedback))}


@app.post("/v2/autoindex/optimize")
async def optimize_autoindex(req: AutoIndexOptimizeRequest):
    """Run the closed-loop AutoIndex optimizer over a corpus and validation queries."""
    await _ensure_state()
    corpus = [
        CorpusDocument(
            doc_id=d["doc_id"],
            text=d["text"],
            title=d.get("title", ""),
            topic=d.get("topic", ""),
            source_type=d.get("source_type", "document"),
        )
        for d in req.corpus
        if d.get("doc_id") and d.get("text")
    ]
    val = [
        ValidationExample(query=v["query"], relevant_doc_ids=list(v.get("relevant_doc_ids", [])))
        for v in req.validation_queries
        if v.get("query")
    ]
    initial = await load_active_representation_program(_state.cfg.storage.sqlite_path)
    res = await run_autoindex_loop(
        corpus,
        val,
        initial_config=initial,
        max_iterations=max(1, min(5, req.max_iterations)),
        top_k=req.top_k,
        persist_db_path=_state.cfg.storage.sqlite_path,
        cfg=_state.cfg,
    )
    return {
        "improved": res.improved,
        "program_id": res.best_config.program_id,
        "version": res.best_config.version,
        "baseline_score": res.baseline_metrics.composite_score,
        "best_score": res.best_metrics.composite_score,
        "recall_at_k": res.best_metrics.recall_at_k,
        "ndcg_at_k": res.best_metrics.ndcg_at_k,
        "history": res.history,
    }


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

        ws_kwargs: dict[str, Any] = {
            "history": history,
            "graph_store": _state.graph_store,
            "vector_store": _state.vector_store,
            "cfg": _state.cfg,
        }
        if getattr(_state, "keyword_store", None) is not None:
            ws_kwargs["keyword_store"] = _state.keyword_store
        if getattr(_state, "trajectory_store", None) is not None:
            ws_kwargs["trajectory_store"] = _state.trajectory_store

        result = await run_research(query_text, **ws_kwargs)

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
