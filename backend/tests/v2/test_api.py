"""
Unit tests for the TraceMind v2 FastAPI Layer (Step 15).

All external agent/storage calls mocked. Tests cover:
  - GET /v2/health -> basic health status
  - POST /v2/query (chat route) -> returns query response with chat answer
  - POST /v2/query (clarification route) -> returns query response with clarification question
  - POST /v2/query (research route) -> returns query response with report details, cached report
  - GET /v2/report/{id} -> retrieves a report from cache, 404 on missing
  - POST /v2/voice -> uploads audio file and processes voice query successfully
  - WS /v2/ws -> WebSocket handshake and JSON result frame
"""

from __future__ import annotations

import base64
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.v2.api import app, _state, _report_cache
from app.v2.orchestrator import OrchestratorResult
from app.v2.agents.chat_agent import ChatResult
from app.v2.agents.report_service import ResearchReport
from app.v2.voice_pipeline import TTSResult


@pytest.fixture(autouse=True)
def setup_mock_state():
    """Initializes app state mocks so lifespan is bypassed/stubbed during tests."""
    _state.graph_store = AsyncMock()
    _state.vector_store = AsyncMock()
    _state.cfg = MagicMock()
    _report_cache.clear()
    yield
    _report_cache.clear()


# ===========================================================================
# Health Route
# ===========================================================================

def test_health_check():
    with TestClient(app) as client:
        response = client.get("/v2/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["version"] == "2.0.0"
    assert "timestamp" in data


# ===========================================================================
# Text Query Route
# ===========================================================================

def test_query_route_chat():
    chat_val = ChatResult(answer="This is a chat answer", grounded=True, needs_research=False, sources_used=[])
    orchestrator_val = OrchestratorResult(route="chat", chat_result=chat_val)

    with patch("app.v2.api.run_research", new=AsyncMock(return_value=orchestrator_val)):
        with TestClient(app) as client:
            response = client.post("/v2/query", json={"query": "test query", "history": []})

    assert response.status_code == 200
    data = response.json()
    assert data["route"] == "chat"
    assert data["answer"] == "This is a chat answer"


def test_query_route_clarification():
    orchestrator_val = OrchestratorResult(route="clarification", clarification_question="Are you sure?")

    with patch("app.v2.api.run_research", new=AsyncMock(return_value=orchestrator_val)):
        with TestClient(app) as client:
            response = client.post("/v2/query", json={"query": "test query"})

    assert response.status_code == 200
    data = response.json()
    assert data["route"] == "clarification"
    assert data["question"] == "Are you sure?"


def test_query_route_research():
    report_val = ResearchReport(
        topic="Rust", title="Rust Study", executive_summary="Summary text",
        key_findings=["Finding 1"], sections=[], references=[], markdown="# Markdown report"
    )
    orchestrator_val = OrchestratorResult(route="research", report=report_val, sources_found=5, chunks_indexed=3)

    with patch("app.v2.api.run_research", new=AsyncMock(return_value=orchestrator_val)):
        with TestClient(app) as client:
            response = client.post("/v2/query", json={"query": "deep research"})

    assert response.status_code == 200
    data = response.json()
    assert data["route"] == "research"
    assert data["report_title"] == "Rust Study"
    assert data["report_id"] is not None
    assert data["markdown"] == "# Markdown report"
    assert data["sources_found"] == 5
    assert data["chunks_indexed"] == 3


def test_query_route_empty_query():
    with TestClient(app) as client:
        response = client.post("/v2/query", json={"query": "   "})
    assert response.status_code == 400


# ===========================================================================
# Report Retrieval Route
# ===========================================================================

def test_get_report_success():
    report_val = ResearchReport(
        topic="Rust", title="Rust Study", executive_summary="Summary text",
        key_findings=["Finding 1"], sections=[], references=[], markdown="# Markdown report"
    )
    _report_cache["report_123"] = {
        "report": report_val,
        "markdown": "# Markdown report"
    }

    with TestClient(app) as client:
        response = client.get("/v2/report/report_123")

    assert response.status_code == 200
    data = response.json()
    assert data["title"] == "Rust Study"
    assert data["markdown"] == "# Markdown report"


def test_get_report_404():
    with TestClient(app) as client:
        response = client.get("/v2/report/report_missing")
    assert response.status_code == 404


# ===========================================================================
# Voice Query Route
# ===========================================================================

def test_voice_route_success():
    fake_audio = b"fake synthesized voice"
    tts_result = TTSResult(audio_bytes=fake_audio, text="Voice text", format="mp3")

    with patch("app.v2.api.voice_query", new=AsyncMock(return_value=("User input", tts_result))):
        with TestClient(app) as client:
            response = client.post(
                "/v2/voice",
                files={"audio": ("test.webm", b"raw audio data", "audio/webm")},
                data={"history_json": "[]"}
            )

    assert response.status_code == 200
    data = response.json()
    assert data["transcript"] == "User input"
    assert data["response_text"] == "Voice text"
    assert data["audio_base64"] == base64.b64encode(fake_audio).decode()
    assert data["audio_format"] == "mp3"


# ===========================================================================
# WebSocket Route
# ===========================================================================

def test_websocket_endpoint():
    chat_val = ChatResult(answer="WS Chat reply", grounded=True, needs_research=False, sources_used=[])
    orchestrator_val = OrchestratorResult(route="chat", chat_result=chat_val)

    with patch("app.v2.api.run_research", new=AsyncMock(return_value=orchestrator_val)):
        with TestClient(app) as client:
            with client.websocket_connect("/v2/ws") as websocket:
                websocket.send_json({"query": "Hello", "history": []})

                frame_1 = websocket.receive_json()
                assert frame_1["type"] == "progress"

                frame_2 = websocket.receive_json()
                assert frame_2["type"] == "progress"

                frame_3 = websocket.receive_json()
                assert frame_3["type"] == "result"
                assert frame_3["data"]["route"] == "chat"
                assert frame_3["data"]["answer"] == "WS Chat reply"


# ===========================================================================
# Study Graph, Feedback, and AutoIndex Routes
# ===========================================================================

def test_graph_topics_and_feedback_and_study_ingest():
    with TestClient(app) as client:
        _state.trajectory_store = AsyncMock()
        _state.trajectory_store.record_feedback = AsyncMock(return_value=True)

        fb_resp = client.post("/v2/feedback", json={"trajectory_id": "traj_1", "feedback": 1})
        assert fb_resp.status_code == 200
        assert fb_resp.json()["status"] == "recorded"

        with patch("app.v2.api.StudyMemoryIngestor.ingest_study_turn", new=AsyncMock(return_value=MagicMock(
            skipped=False, topic="Hybrid Retrieval", nodes_added=2, edges_added=1, chunks_indexed=1, entities=["RRF"]
        ))):
            ingest_resp = client.post("/v2/study/ingest", json={
                "user_query": "Explain RRF",
                "assistant_answer": "Reciprocal rank fusion merges ranked retrieval lists.",
            })
        assert ingest_resp.status_code == 200
        assert ingest_resp.json()["topic"] == "Hybrid Retrieval"

        topics_resp = client.get("/v2/graph/topics")
        assert topics_resp.status_code == 200
        assert isinstance(topics_resp.json(), list)


def test_autoindex_optimize_route():
    with TestClient(app) as client:
        opt_resp = client.post("/v2/autoindex/optimize", json={
            "corpus": [
                {"doc_id": "d1", "title": "BM25", "topic": "Search", "text": "BM25 ranks lexical matches."}
            ],
            "validation_queries": [
                {"query": "BM25 lexical", "relevant_doc_ids": ["d1"]}
            ],
            "max_iterations": 1,
        })
    assert opt_resp.status_code == 200
    assert "best_score" in opt_resp.json()
