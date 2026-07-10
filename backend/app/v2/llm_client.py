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
import time
from typing import Any, Optional

import httpx
from openai import AsyncOpenAI, APITimeoutError, APIConnectionError, RateLimitError

from app.v2.config_loader import V2Config, get_v2_config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Retry helper
# ---------------------------------------------------------------------------

_RETRYABLE = (APITimeoutError, APIConnectionError, RateLimitError)


async def _with_retry(coro_fn, *, retries: int = 1, backoff: float = 1.5):
    """
    Call an async coroutine function.  On retryable errors, wait `backoff`
    seconds and try once more.  Non-retryable errors propagate immediately.
    """
    last_exc: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            return await coro_fn()
        except _RETRYABLE as exc:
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
        except Exception:
            raise
    raise last_exc  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Client factory (cached per config, not per call)
# ---------------------------------------------------------------------------

_client_cache: dict[str, AsyncOpenAI] = {}


def _get_client(cfg: V2Config) -> AsyncOpenAI:
    """Return a cached AsyncOpenAI client configured for OpenRouter."""
    key = cfg.llm.base_url
    if key not in _client_cache:
        _client_cache[key] = AsyncOpenAI(
            api_key=cfg.openrouter_api_key or "no-key",
            base_url=cfg.llm.base_url,
            timeout=cfg.llm.timeout_seconds,
        )
    return _client_cache[key]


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
    client = _get_client(cfg)
    tokens = max_tokens or cfg.llm.max_tokens

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": tokens,
        "temperature": temperature,
    }
    if response_format == "json_object":
        kwargs["response_format"] = {"type": "json_object"}

    async def _call():
        response = await client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""

    content = await _with_retry(_call)
    return content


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
