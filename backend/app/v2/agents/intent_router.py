"""
TraceMind v2 — Intent Router (Agent #1, AGENTS.md §1)

Input:  raw user text (already transcribed if voice)
Output: IntentResult(route, confidence)
  route: "chat" | "deep_research" | "wiki_query"
  confidence: float 0..1

Model: cheap tier (reads cfg.llm.cheap_model from config — never hardcoded)

Design:
  - Keyword fast-path first: catches obvious cases without an LLM call
    (saves tokens, keeps latency under ~100ms for the most common queries)
  - LLM fallback: structured JSON prompt for ambiguous cases
  - Both paths share the same output type, so callers don't care which fired
  - Timeout + one retry enforced via llm_client.chat_completion_json

This agent is called both by the text chat entry point AND by the voice
pipeline's Intent Classifier step (same agent, two callers — per AGENTS.md).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Literal, Optional

from app.v2.config_loader import V2Config, get_v2_config
from app.v2.llm_client import chat_completion_json

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Output type
# ---------------------------------------------------------------------------

Route = Literal["chat", "deep_research", "wiki_query"]


@dataclass
class IntentResult:
    route: Route
    confidence: float          # 0..1
    reasoning: str = ""        # brief justification (for logging/debugging)
    fast_path: bool = False    # True if the keyword fast-path fired (no LLM used)


# ---------------------------------------------------------------------------
# Keyword fast-path patterns
# (ASSUMPTION: English-only for v1; multilingual keyword expansion is v1.5)
# ---------------------------------------------------------------------------

_WIKI_PATTERNS = [
    r"\bwhat is\b",
    r"\bwho is\b",
    r"\bdefine\b",
    r"\bexplain\b",
    r"\btell me about\b",
    r"\bdescription of\b",
]

_DEEP_RESEARCH_PATTERNS = [
    r"\bresearch\b",
    r"\bdeep dive\b",
    r"\bcomprehensive\b",
    r"\banalyze\b",
    r"\bstudy\b",
    r"\binvestigate\b",
    r"\bwrite a report\b",
    r"\bsurvey\b",
    r"\bcompare .{3,50} and\b",
    r"\bpros and cons\b",
    r"\bstate of the art\b",
    r"\blatest research\b",
]

_CHAT_PATTERNS = [
    r"\bhi\b",
    r"\bhello\b",
    r"\bthanks\b",
    r"\bthank you\b",
    r"\bhelp me\b",
    r"\bhow do I\b",
    r"\bcan you\b",
    r"\bwhat should\b",
    r"\bshould I\b",
]

# Compile once
_WIKI_RE = [re.compile(p, re.IGNORECASE) for p in _WIKI_PATTERNS]
_DR_RE   = [re.compile(p, re.IGNORECASE) for p in _DEEP_RESEARCH_PATTERNS]
_CHAT_RE = [re.compile(p, re.IGNORECASE) for p in _CHAT_PATTERNS]


def _keyword_route(text: str) -> Optional[IntentResult]:
    """
    Return a high-confidence IntentResult if a strong keyword matches,
    or None if the input is ambiguous (LLM fallback needed).
    """
    # Deep research check first (strongest signal)
    for pattern in _DR_RE:
        if pattern.search(text):
            return IntentResult(
                route="deep_research",
                confidence=0.90,
                reasoning=f"keyword match: {pattern.pattern}",
                fast_path=True,
            )

    # Wiki check
    for pattern in _WIKI_RE:
        if pattern.search(text):
            # Short queries with "what is / who is" → wiki_query
            # Long, complex queries → might still be deep_research → use LLM
            if len(text.split()) <= 10:
                return IntentResult(
                    route="wiki_query",
                    confidence=0.85,
                    reasoning=f"keyword match: {pattern.pattern}",
                    fast_path=True,
                )

    # Chat check
    for pattern in _CHAT_RE:
        if pattern.search(text):
            return IntentResult(
                route="chat",
                confidence=0.85,
                reasoning=f"keyword match: {pattern.pattern}",
                fast_path=True,
            )

    return None  # ambiguous — fall through to LLM


# ---------------------------------------------------------------------------
# LLM prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are an intent classifier for a research AI assistant.
Classify the user's message into exactly one of three routes:

- "chat"           — conversational question, short factual lookup, greeting,
                     general help, follow-up that refers to prior context
- "wiki_query"     — lookup of a specific named entity, concept, technology,
                     or person that might already exist in the knowledge base
- "deep_research"  — request for comprehensive research, comparison, analysis,
                     survey, or report; implies multiple sources needed

Respond ONLY with valid JSON in this exact shape:
{"route": "<chat|wiki_query|deep_research>", "confidence": <0.0-1.0>, "reasoning": "<one sentence>"}

Rules:
- confidence should reflect your certainty (0.9+ = very clear, 0.6-0.9 = likely, <0.6 = uncertain)
- If uncertain between chat and wiki_query, prefer chat
- If uncertain between wiki_query and deep_research, prefer deep_research
- Never output anything outside the JSON object"""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def classify_intent(
    text: str,
    *,
    cfg: Optional[V2Config] = None,
    skip_fast_path: bool = False,   # set True in tests that need LLM path
) -> IntentResult:
    """
    Classify the intent of `text` and return an IntentResult.

    Fast-path: keyword patterns catch obvious cases (no LLM, ~0ms).
    LLM path : sends to cheap_model via OpenRouter (timeout + retry
               enforced by llm_client).

    Failure mode: if the LLM call fails after retries, returns a
    conservative "chat" result with low confidence rather than crashing
    the pipeline.
    """
    if cfg is None:
        cfg = get_v2_config()

    # 1. Keyword fast-path
    if not skip_fast_path:
        fast = _keyword_route(text)
        if fast is not None:
            logger.debug(
                "Intent fast-path: route=%s conf=%.2f text=%r",
                fast.route, fast.confidence, text[:80],
            )
            return fast

    # 2. LLM path — model read from config, never hardcoded
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]

    try:
        parsed = await chat_completion_json(
            messages,
            model=cfg.llm.cheap_model,   # cheap tier per AGENTS.md §1
            max_tokens=128,
            temperature=0.0,
            cfg=cfg,
        )
        route_raw = str(parsed.get("route", "chat")).lower()
        if route_raw not in ("chat", "wiki_query", "deep_research"):
            route_raw = "chat"
        confidence = float(parsed.get("confidence", 0.7))
        confidence = max(0.0, min(1.0, confidence))
        reasoning = str(parsed.get("reasoning", ""))

        result = IntentResult(
            route=route_raw,       # type: ignore[arg-type]
            confidence=confidence,
            reasoning=reasoning,
            fast_path=False,
        )
        logger.info(
            "Intent LLM: route=%s conf=%.2f text=%r",
            result.route, result.confidence, text[:80],
        )
        return result

    except Exception as exc:
        # Graceful degradation: log and return conservative fallback
        logger.error("Intent Router LLM failed, defaulting to chat: %s", exc)
        return IntentResult(
            route="chat",
            confidence=0.5,
            reasoning=f"fallback (LLM error: {type(exc).__name__})",
            fast_path=False,
        )
