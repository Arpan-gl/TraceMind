"""
TraceMind v2 — OpenRouter LLM client.

Single entry point for all agent LLM calls. Enforces:
  - Model id always read from V2Config (never hardcoded at call site)
  - Timeout + one retry with exponential backoff on any transient error
  - Structured JSON response parsing (used by agents that need typed output)

Uses the openai-compatible OpenRouter API via the `openai` SDK with a custom
base_url — no extra dependency needed.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, Optional

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    RateLimitError,
)

from app.v2.config_loader import V2Config, get_v2_config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Retry helper
# ---------------------------------------------------------------------------

_RETRYABLE = (APITimeoutError, APIConnectionError, RateLimitError)
_GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, _RETRYABLE):
        return True
    if isinstance(exc, APIStatusError) and exc.status_code >= 500:
        return True
    return False


async def _with_retry(coro_fn, *, retries: int = 2, backoff: float = 1.5):
    """
    Call an async coroutine function. On retryable errors, wait with
    exponential backoff and retry. Non-retryable errors propagate immediately.
    """
    last_exc: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            return await coro_fn()
        except Exception as exc:
            if not _is_retryable(exc):
                raise
            last_exc = exc
            if attempt < retries:
                wait = backoff * (2 ** attempt)
                logger.warning(
                    "LLM call failed (attempt %d/%d), retrying in %.1fs: %s",
                    attempt + 1,
                    retries + 1,
                    wait,
                    exc,
                )
                await asyncio.sleep(wait)
    raise last_exc  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Client factory (cached per (base_url, api_key))
# ---------------------------------------------------------------------------

_client_cache: dict[tuple[str, str], AsyncOpenAI] = {}


def _get_client(base_url: str, api_key: str, timeout: int) -> AsyncOpenAI:
    """Return a cached AsyncOpenAI client for the given endpoint and key."""
    key = (base_url, api_key)
    if key not in _client_cache:
        _client_cache[key] = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
        )
    return _client_cache[key]


async def _invoke_openai_compatible(
    *,
    base_url: str,
    api_key: str,
    timeout: int,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    response_format: Optional[str],
) -> str:
    client = _get_client(base_url, api_key, timeout)
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if response_format == "json_object":
        kwargs["response_format"] = {"type": "json_object"}

    async def _call(call_kwargs: dict[str, Any]) -> str:
        response = await client.chat.completions.create(**call_kwargs)
        if not response.choices:
            raise RuntimeError("LLM returned empty choices")
        return response.choices[0].message.content or ""

    try:
        return await _with_retry(lambda: _call(kwargs))
    except BadRequestError:
        if "response_format" not in kwargs:
            raise
        logger.warning(
            "Model %s rejected response_format=json_object; retrying without it",
            model,
        )
        fallback_kwargs = {k: v for k, v in kwargs.items() if k != "response_format"}
        return await _with_retry(lambda: _call(fallback_kwargs))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def chat_completion(
    messages: list[dict[str, str]],
    *,
    model: str,                         # must come from config, never hardcoded
    response_format: Optional[str] = None,  # "json_object" | None
    max_tokens: Optional[int] = None,
    temperature: float = 0.2,
    cfg: Optional[V2Config] = None,
) -> str:
    """
    Send a chat completion request to OpenRouter.

    Args:
        messages:        list of {role, content} dicts
        model:           OpenRouter model string (read from config by caller)
        response_format: set to "json_object" to get structured JSON output
        max_tokens:      override config default if set
        temperature:     sampling temperature
        cfg:             V2Config (uses get_v2_config() if not provided)

    Returns:
        The assistant message content as a string.

    Raises:
        Any unretried exception from OpenRouter (caller should handle).
    """
    if cfg is None:
        cfg = get_v2_config()
    tokens = max_tokens or cfg.llm.max_tokens
    openrouter_key = cfg.openrouter_api_key.strip()
    groq_key = cfg.groq_api_key.strip()

    if openrouter_key:
        try:
            return await _invoke_openai_compatible(
                base_url=cfg.llm.base_url,
                api_key=openrouter_key,
                timeout=cfg.llm.timeout_seconds,
                model=model,
                messages=messages,
                max_tokens=tokens,
                temperature=temperature,
                response_format=response_format,
            )
        except Exception as exc:
            if not groq_key:
                raise
            logger.warning(
                "OpenRouter call failed for model %s (%s); falling back to Groq",
                model,
                exc,
            )

    if groq_key:
        groq_model = os.getenv("DEFAULT_GROQ_MODEL", "llama-3.1-8b-instant").strip() or "llama-3.1-8b-instant"
        return await _invoke_openai_compatible(
            base_url=_GROQ_BASE_URL,
            api_key=groq_key,
            timeout=cfg.llm.timeout_seconds,
            model=groq_model,
            messages=messages,
            max_tokens=tokens,
            temperature=temperature,
            response_format=response_format,
        )

    raise RuntimeError("No LLM API key configured (set OPENROUTER_API_KEY or GROQ_API_KEY)")


async def chat_completion_json(
    messages: list[dict[str, str]],
    *,
    model: str,
    max_tokens: Optional[int] = None,
    temperature: float = 0.2,
    cfg: Optional[V2Config] = None,
) -> dict[str, Any]:
    """
    Like chat_completion, but enforces JSON output and parses the result.
    Falls back to best-effort JSON extraction if the model doesn't wrap
    cleanly (some cheaper models ignore response_format).
    """
    raw = await chat_completion(
        messages,
        model=model,
        response_format="json_object",
        max_tokens=max_tokens,
        temperature=temperature,
        cfg=cfg,
    )
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Best-effort: find first {...} block in the response
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start != -1 and end > start:
            try:
                return json.loads(raw[start:end])
            except json.JSONDecodeError:
                pass
        logger.warning("LLM returned non-JSON content: %s", raw[:200])
        return {"raw": raw}
