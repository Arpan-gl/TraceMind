"""
TraceMind v2 — Voice Pipeline (ARCHITECTURE.md §3.4, AGENTS.md §14)

STT:  Groq Whisper API (whisper-large-v3) — free tier, no usage cap on dev.
TTS:  gTTS (Google Text-to-Speech, free, no API key) as primary.
      Falls back to returning plain text if TTS fails.

The voice pipeline wraps the Orchestrator:
  audio bytes → STT → text query → Orchestrator → answer text → TTS → audio bytes

All I/O is bytes-based so the API layer can stream it directly over WebSocket.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
from dataclasses import dataclass
from typing import Optional

import httpx

from app.v2.config_loader import V2Config, get_v2_config

logger = logging.getLogger(__name__)

# Groq STT endpoint
_GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


# ---------------------------------------------------------------------------
# Output types
# ---------------------------------------------------------------------------

@dataclass
class STTResult:
    transcript: str
    language: str = "en"
    confidence: float = 1.0


@dataclass
class TTSResult:
    audio_bytes: Optional[bytes]   # None if TTS not available
    text: str                      # always set — fallback for text-only clients
    format: str = "mp3"


# ---------------------------------------------------------------------------
# STT — Groq Whisper
# ---------------------------------------------------------------------------

async def transcribe_audio(
    audio_bytes: bytes,
    *,
    filename: str = "audio.webm",
    language: str = "en",
    cfg: Optional[V2Config] = None,
) -> STTResult:
    """
    Transcribe audio bytes using Groq Whisper.

    Requires GROQ_API_KEY in environment.
    Returns empty transcript on failure (no crash).

    Args:
        audio_bytes: raw audio bytes (webm, mp3, wav, ogg supported by Groq)
        filename:    original filename (Groq uses extension to detect format)
        language:    ISO-639-1 language code hint
        cfg:         V2Config
    """
    if cfg is None:
        cfg = get_v2_config()

    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        logger.warning("GROQ_API_KEY not set — STT unavailable, returning empty transcript")
        return STTResult(transcript="", language=language)

    headers = {"Authorization": f"Bearer {api_key}"}
    timeout = float(cfg.stt.timeout_seconds)

    for attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                files = {"file": (filename, audio_bytes, "audio/webm")}
                data = {
                    "model": cfg.stt.model,   # whisper-large-v3 from config
                    "language": language,
                    "response_format": "json",
                }
                resp = await client.post(_GROQ_STT_URL, headers=headers,
                                         files=files, data=data)
                resp.raise_for_status()
                result = resp.json()
                transcript = result.get("text", "").strip()
                logger.info("STT: transcribed %d chars", len(transcript))
                return STTResult(transcript=transcript, language=language)

        except httpx.TimeoutException:
            if attempt == 0:
                logger.warning("STT timeout, retrying...")
                await asyncio.sleep(1.5)
            else:
                logger.error("STT timeout after retry")
        except httpx.HTTPStatusError as exc:
            logger.error("STT HTTP error %d: %s", exc.response.status_code, exc)
            break
        except Exception as exc:
            logger.error("STT unexpected error: %s", exc)
            break

    return STTResult(transcript="", language=language)


# ---------------------------------------------------------------------------
# TTS — gTTS (free, no API key)
# ---------------------------------------------------------------------------

async def synthesize_speech(
    text: str,
    *,
    language: str = "en",
    slow: bool = False,
) -> TTSResult:
    """
    Convert text to speech using gTTS (Google Text-to-Speech).

    gTTS is free and requires no API key.
    Falls back gracefully if gTTS is unavailable or text is empty.

    Returns TTSResult with audio_bytes=None if synthesis fails.
    Audio format: mp3.
    """
    if not text.strip():
        return TTSResult(audio_bytes=None, text=text)

    # Cap text to avoid very long audio generation
    text_to_speak = text[:2000]

    def _sync_tts() -> bytes:
        from gtts import gTTS
        buf = io.BytesIO()
        tts = gTTS(text=text_to_speak, lang=language, slow=slow)
        tts.write_to_fp(buf)
        buf.seek(0)
        return buf.read()

    try:
        audio_bytes = await asyncio.to_thread(_sync_tts)
        logger.info("TTS: synthesized %d bytes for %d chars", len(audio_bytes), len(text_to_speak))
        return TTSResult(audio_bytes=audio_bytes, text=text, format="mp3")
    except ImportError:
        logger.warning("gTTS not installed — TTS unavailable (pip install gTTS to enable)")
        return TTSResult(audio_bytes=None, text=text)
    except Exception as exc:
        logger.error("TTS synthesis failed: %s", exc)
        return TTSResult(audio_bytes=None, text=text)


# ---------------------------------------------------------------------------
# Voice pipeline end-to-end helper
# ---------------------------------------------------------------------------

async def voice_query(
    audio_bytes: bytes,
    history: list[dict],
    *,
    graph_store,
    vector_store,
    keyword_store=None,
    trajectory_store=None,
    user_id: str = "",
    conversation_id: str = "",
    cfg: Optional[V2Config] = None,
) -> tuple[str, TTSResult]:
    """
    Full voice pipeline:
      audio_bytes -> STT -> Hybrid Orchestrator -> answer text -> TTS
    """
    from app.v2.agents.chat_agent import chat
    from app.v2.agents.intent_router import classify_intent
    from app.v2.llm_client import chat_completion
    from app.v2.orchestrator import run_hybrid_orchestrator, run_research

    if cfg is None:
        cfg = get_v2_config()

    stt = await transcribe_audio(audio_bytes, cfg=cfg)
    if not stt.transcript:
        tts = await synthesize_speech("Sorry, I couldn't understand the audio. Please try again.")
        return "", tts

    if keyword_store is not None:
        result = await run_hybrid_orchestrator(
            stt.transcript,
            history=history,
            graph_store=graph_store,
            vector_store=vector_store,
            keyword_store=keyword_store,
            trajectory_store=trajectory_store,
            user_id=user_id,
            conversation_id=conversation_id,
            cfg=cfg,
        )
        if result.route == "chat" and result.chat_result:
            answer_text = result.chat_result.answer
        elif result.route == "clarification":
            answer_text = result.clarification_question
        elif result.route == "research" and result.report:
            answer_text = result.report.executive_summary
        else:
            answer_text = "I completed the research. Please check the report."
    else:
        try:
            intent = await classify_intent(stt.transcript, cfg=cfg)
        except Exception:
            intent = None

        if intent and intent.route == "deep_research":
            result = await run_research(
                stt.transcript,
                history=history,
                graph_store=graph_store,
                vector_store=vector_store,
                cfg=cfg,
            )
            if result.route == "clarification":
                answer_text = result.clarification_question
            elif result.route == "research" and result.report:
                answer_text = result.report.executive_summary
            else:
                answer_text = "I completed the research. Please check the report."
        else:
            chat_result = await chat(
                stt.transcript,
                history=history,
                graph_store=graph_store,
                vector_store=vector_store,
                cfg=cfg,
            )
            if chat_result.grounded and not chat_result.needs_research:
                answer_text = chat_result.answer
            else:
                messages = [
                    {"role": "system", "content": "Answer the user's spoken question clearly and briefly."},
                    *history[-6:],
                    {"role": "user", "content": stt.transcript},
                ]
                answer_text = await chat_completion(
                    messages,
                    model=cfg.llm.default_model,
                    max_tokens=min(512, cfg.llm.max_tokens),
                    temperature=0.2,
                    cfg=cfg,
                )

    # gTTS adds another network round trip; keep it opt-in so text answers are
    # returned as soon as OpenRouter completes.
    tts = (
        await synthesize_speech(answer_text)
        if os.getenv("VOICE_TTS_ENABLED", "false").lower() == "true"
        else TTSResult(audio_bytes=None, text=answer_text)
    )
    return stt.transcript, tts
