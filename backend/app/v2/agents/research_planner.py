"""
TraceMind v2 — Research Planner (Agent #3, AGENTS.md §3)

Input:  clarified topic / research brief (str)
Output: ResearchPlan(sub_questions, source_adapters, round_count)

The planner decides:
  - What sub-questions to explore (list of str)
  - Which source adapters to invoke (subset of: web, github, paper)
  - How many query rounds to run (default from config, capped at config max)

Model: default tier (cfg.llm.default_model) — this is a planning call that
       benefits from the stronger model's reasoning.
Timeout + one retry via llm_client.

The plan is consumed by the Orchestrator (Build Order step 13), which runs
the Source Agents in parallel via asyncio.gather.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from app.v2.config_loader import V2Config, get_v2_config
from app.v2.llm_client import chat_completion_json

logger = logging.getLogger(__name__)

# Valid source adapter identifiers (matches SourceAdapter interface, step 7)
VALID_ADAPTERS = frozenset({"web", "github", "paper"})

# ---------------------------------------------------------------------------
# Output type
# ---------------------------------------------------------------------------

@dataclass
class ResearchPlan:
    topic: str
    sub_questions: list[str]
    source_adapters: list[str]       # subset of VALID_ADAPTERS
    round_count: int                 # how many fan-out rounds to run
    low_confidence: bool = False     # True → planner suggests re-clarifying
    reasoning: str = ""


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are a research planning agent for a deep-research AI system.

Given a research topic, produce a structured research plan as JSON.

Respond ONLY with valid JSON in this exact shape:
{
  "sub_questions": ["<question 1>", "<question 2>", ...],
  "source_adapters": ["web", "github", "paper"],
  "round_count": 2,
  "low_confidence": false,
  "reasoning": "<one sentence about the plan>"
}

Rules for sub_questions:
- Generate 3-6 focused sub-questions that together fully cover the topic.
- Each sub-question should be answerable by a web search or paper search.
- Avoid overlapping sub-questions.

Rules for source_adapters:
- "web" is always included.
- Include "github" if the topic involves software, code, or open-source projects.
- Include "paper" if the topic involves academic research, ML, science, or medicine.
- Do NOT include adapters that are clearly irrelevant.

Rules for round_count:
- Use 2 for most topics (default).
- Use 3 only for very broad or complex topics.
- Never exceed 3.

Rules for low_confidence:
- Set to true ONLY if the topic is still too vague after clarification and
  you cannot generate good sub-questions. This triggers a second clarification.
"""


# ---------------------------------------------------------------------------
# Fallback plan generator (no LLM needed)
# ---------------------------------------------------------------------------

def _fallback_plan(topic: str, cfg: V2Config) -> ResearchPlan:
    """
    Minimal plan used when LLM fails.
    Generates generic sub-questions so the pipeline can continue.
    """
    return ResearchPlan(
        topic=topic,
        sub_questions=[
            f"What is {topic}?",
            f"What are the key concepts and terminology of {topic}?",
            f"What are recent developments in {topic}?",
            f"What are the main challenges and open problems in {topic}?",
        ],
        source_adapters=["web"],
        round_count=cfg.research.query_rounds,
        low_confidence=False,
        reasoning="fallback plan (LLM unavailable)",
    )


def _validate_adapters(raw: list) -> list[str]:
    """Keep only valid adapter names; always include 'web' as minimum."""
    valid = [a for a in raw if a in VALID_ADAPTERS]
    if "web" not in valid:
        valid.insert(0, "web")
    return valid


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def plan_research(
    topic: str,
    *,
    cfg: Optional[V2Config] = None,
) -> ResearchPlan:
    """
    Produce a ResearchPlan for `topic`.

    Uses default_model (stronger reasoning needed for planning).
    On failure, returns a safe fallback plan that always includes the 'web'
    adapter with generic sub-questions.
    """
    if cfg is None:
        cfg = get_v2_config()

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": f'Research topic: "{topic}"'},
    ]

    try:
        parsed = await chat_completion_json(
            messages,
            model=cfg.llm.default_model,   # default tier per AGENTS.md §3
            max_tokens=512,
            temperature=0.2,
            cfg=cfg,
        )

        sub_questions = [str(q) for q in parsed.get("sub_questions", []) if q]
        if not sub_questions:
            sub_questions = _fallback_plan(topic, cfg).sub_questions

        adapters_raw = parsed.get("source_adapters", ["web"])
        source_adapters = _validate_adapters(adapters_raw)

        round_count = int(parsed.get("round_count", cfg.research.query_rounds))
        # Hard cap at config max to prevent runaway costs
        round_count = max(1, min(round_count, cfg.research.query_rounds))

        low_confidence = bool(parsed.get("low_confidence", False))
        reasoning = str(parsed.get("reasoning", ""))

        plan = ResearchPlan(
            topic=topic,
            sub_questions=sub_questions,
            source_adapters=source_adapters,
            round_count=round_count,
            low_confidence=low_confidence,
            reasoning=reasoning,
        )
        logger.info(
            "Research plan: %d sub-questions, adapters=%s, rounds=%d, topic=%r",
            len(plan.sub_questions),
            plan.source_adapters,
            plan.round_count,
            topic[:60],
        )
        return plan

    except Exception as exc:
        logger.error("Research Planner LLM failed, using fallback plan: %s", exc)
        return _fallback_plan(topic, cfg)
