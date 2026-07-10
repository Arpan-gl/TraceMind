"""
TraceMind v2 — Clarification Agent (Agent #2, AGENTS.md §2)

Input:  research topic (str)
Output: ClarificationResult(needs_clarification, question, pass_through_topic)

Only fires when:
  - Topic is under ~4 words with no clear scope, OR
  - The Research Planner later flags low confidence (passed back in)

If the topic is unambiguous, returns pass_through_topic (the original topic)
with needs_clarification=False so the pipeline continues without waiting
for user input.

Model: cheap tier (cfg.llm.cheap_model)
Timeout + one retry via llm_client.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

from app.v2.config_loader import V2Config, get_v2_config
from app.v2.llm_client import chat_completion_json

logger = logging.getLogger(__name__)

# Threshold: topics with fewer words than this AND no qualifying scopes
# are candidates for clarification.
SHORT_TOPIC_WORDS = 4

# ---------------------------------------------------------------------------
# Output type
# ---------------------------------------------------------------------------

@dataclass
class ClarificationResult:
    needs_clarification: bool
    question: str = ""           # the clarifying question to ask the user
    pass_through_topic: str = "" # original topic if no clarification needed
    reasoning: str = ""          # why clarification was (or wasn't) triggered


# ---------------------------------------------------------------------------
# Heuristic scope detector
# ---------------------------------------------------------------------------

# Patterns that make a short topic "self-scoped" — no clarification needed
# ASSUMPTION: English-only for v1
_SCOPE_PATTERNS = [
    r"\bin\b",            # "LLMs in finance"
    r"\bfor\b",           # "Rust for embedded"
    r"\bvs\b",            # "Python vs Go"
    r"\bversus\b",
    r"\bwith\b",          # "attention with transformers"
    r"\busing\b",
    r"\b202[0-9]\b",      # year anchor
    r"\bargentina\b",
    r"\bhistory\b",
    r"\barchitecture\b",
    r"\bperformance\b",
    r"\bcost\b",
    r"\bsecurity\b",
    r"\bpaper\b",
    r"\breview\b",
    r"\bcomparison\b",
]
_SCOPE_RE = [re.compile(p, re.IGNORECASE) for p in _SCOPE_PATTERNS]


def _is_ambiguous(topic: str) -> bool:
    """
    Return True if the topic is short AND lacks scope qualifiers.
    Short = <= SHORT_TOPIC_WORDS meaningful words.
    """
    words = [w for w in topic.split() if len(w) > 1]
    if len(words) > SHORT_TOPIC_WORDS:
        return False
    for pattern in _SCOPE_RE:
        if pattern.search(topic):
            return False
    return True


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are a research scoping assistant.

Given a research topic, decide if it is too vague to research without
clarification. A topic is too vague if it is a single word or short phrase
with no field, scope, time period, or specific angle (e.g. "agents" or
"ML" are vague; "AI agents for financial trading 2024" is not).

Respond ONLY with valid JSON:
{
  "needs_clarification": true | false,
  "question": "<one precise clarifying question, empty string if not needed>",
  "reasoning": "<one sentence>"
}

Rules:
- If needs_clarification is false, question must be an empty string.
- The clarifying question must be a single, concrete question (not a list).
- Prefer NOT asking for clarification if the topic has any reasonable scope."""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def maybe_clarify(
    topic: str,
    *,
    force: bool = False,         # set True to skip heuristic, always call LLM
    cfg: Optional[V2Config] = None,
) -> ClarificationResult:
    """
    Check if `topic` needs clarification before researching.

    Fast-path: if heuristic says topic is unambiguous → return immediately,
    no LLM call.

    LLM path: cheap_model decides whether a clarifying question is needed.

    Failure mode: on any LLM error, treat topic as unambiguous (don't block
    the pipeline).
    """
    if cfg is None:
        cfg = get_v2_config()

    # Heuristic fast-path
    if not force and not _is_ambiguous(topic):
        logger.debug("Clarification: pass-through for %r (heuristic)", topic)
        return ClarificationResult(
            needs_clarification=False,
            pass_through_topic=topic,
            reasoning="heuristic: topic is specific enough",
        )

    # LLM path
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": f'Research topic: "{topic}"'},
    ]

    try:
        parsed = await chat_completion_json(
            messages,
            model=cfg.llm.cheap_model,
            max_tokens=256,
            temperature=0.0,
            cfg=cfg,
        )
        needs = bool(parsed.get("needs_clarification", False))
        question = str(parsed.get("question", "")).strip()
        reasoning = str(parsed.get("reasoning", ""))

        if needs and not question:
            # LLM said yes but forgot the question — generate a safe default
            question = f"Could you clarify the scope, field, or specific angle of '{topic}'?"

        return ClarificationResult(
            needs_clarification=needs,
            question=question if needs else "",
            pass_through_topic="" if needs else topic,
            reasoning=reasoning,
        )

    except Exception as exc:
        logger.error("Clarification LLM failed, passing through: %s", exc)
        return ClarificationResult(
            needs_clarification=False,
            pass_through_topic=topic,
            reasoning=f"fallback (LLM error: {type(exc).__name__})",
        )
