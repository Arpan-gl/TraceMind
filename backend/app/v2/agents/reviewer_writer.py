"""
TraceMind v2 — Reviewer (Agent #10) + Writer (Agent #11, AGENTS.md §10-11)

Reviewer: critiques a WikiDraft and produces structured ReviewResult
Writer:   applies ReviewResult feedback to produce a revised WikiDraft

Loop (driven by Orchestrator in step 13):
  for round in range(cfg.research.max_revision_rounds):
      review = await review_wiki(draft, topic, cfg=cfg)
      if review.approved:
          break
      draft = await revise_wiki(draft, review, cfg=cfg)

Both agents use default_model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from app.v2.agents.wiki_generator import WikiDraft, WikiSection
from app.v2.config_loader import V2Config, get_v2_config
from app.v2.llm_client import chat_completion_json

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reviewer types + agent
# ---------------------------------------------------------------------------

@dataclass
class ReviewIssue:
    section_heading: str   # which section has the issue (empty = whole article)
    issue: str
    severity: str          # "minor" | "major" | "critical"


@dataclass
class ReviewResult:
    approved: bool
    score: float                              # 0..1 quality score
    issues: list[ReviewIssue] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    reasoning: str = ""


_REVIEW_SYSTEM = """You are a quality reviewer for research wiki articles.

Review the provided wiki draft and assess its quality.

Respond ONLY with valid JSON:
{
  "approved": true | false,
  "score": <0.0-1.0>,
  "issues": [
    {"section": "<heading or empty>", "issue": "<description>", "severity": "minor|major|critical"}
  ],
  "suggestions": ["<suggestion 1>", ...],
  "reasoning": "<one sentence overall assessment>"
}

Approval criteria (approved=true requires ALL):
  - score >= 0.75
  - No critical issues
  - At least 2 sections with substantive content
  - Summary is present and informative

Be constructive and specific. If approved, suggestions can still improve the article."""


def _draft_to_text(draft: WikiDraft) -> str:
    """Convert WikiDraft to readable text for the reviewer prompt."""
    lines = [
        f"Title: {draft.title}",
        f"Summary: {draft.summary}",
        "",
    ]
    for s in draft.sections:
        lines.append(f"## {s.heading}")
        lines.append(s.content)
        if s.sources:
            lines.append(f"Sources: {', '.join(s.sources)}")
        lines.append("")
    return "\n".join(lines)


async def review_wiki(
    draft: WikiDraft,
    topic: str,
    *,
    cfg: Optional[V2Config] = None,
) -> ReviewResult:
    """Critique the WikiDraft. Defaults to approved=True on LLM failure."""
    if cfg is None:
        cfg = get_v2_config()

    if not draft.sections:
        return ReviewResult(
            approved=False,
            score=0.0,
            issues=[ReviewIssue("", "Draft has no sections.", "critical")],
            reasoning="Empty draft cannot be approved.",
        )

    draft_text = _draft_to_text(draft)
    messages = [
        {"role": "system", "content": _REVIEW_SYSTEM},
        {
            "role": "user",
            "content": f"Topic: {topic}\n\nArticle to review:\n{draft_text[:6000]}",
        },
    ]

    try:
        parsed = await chat_completion_json(
            messages,
            model=cfg.llm.default_model,
            max_tokens=1024,
            temperature=0.1,
            cfg=cfg,
        )
        approved = bool(parsed.get("approved", False))
        score = max(0.0, min(1.0, float(parsed.get("score", 0.5))))
        issues = [
            ReviewIssue(
                section_heading=str(i.get("section", "")),
                issue=str(i.get("issue", "")),
                severity=str(i.get("severity", "minor")),
            )
            for i in parsed.get("issues", [])
        ]
        return ReviewResult(
            approved=approved,
            score=score,
            issues=issues,
            suggestions=[str(s) for s in parsed.get("suggestions", [])],
            reasoning=str(parsed.get("reasoning", "")),
        )
    except Exception as exc:
        logger.error("Reviewer LLM failed, defaulting to approved: %s", exc)
        # Fail-safe: approve so the pipeline doesn't loop forever
        return ReviewResult(
            approved=True,
            score=0.6,
            reasoning=f"review failed ({type(exc).__name__}) — auto-approved",
        )


# ---------------------------------------------------------------------------
# Writer (Reviser) agent
# ---------------------------------------------------------------------------

_REVISE_SYSTEM = """You are a research wiki editor. You are given a draft article
and a list of review feedback. Revise the article to address the feedback.

Respond ONLY with valid JSON in the same structure as the original:
{
  "title": "<title>",
  "summary": "<revised summary>",
  "sections": [
    {
      "heading": "<heading>",
      "content": "<revised content>",
      "sources": ["<url>"]
    }
  ]
}

Rules:
- Address all critical and major issues from the review.
- Preserve sections that are already good quality.
- Do not add information not present in the original draft.
- Improve clarity, structure, and citation coverage."""


async def revise_wiki(
    draft: WikiDraft,
    review: ReviewResult,
    *,
    cfg: Optional[V2Config] = None,
) -> WikiDraft:
    """Apply reviewer feedback to produce a revised WikiDraft."""
    if cfg is None:
        cfg = get_v2_config()

    if not review.issues and not review.suggestions:
        # Nothing to revise
        return WikiDraft(
            topic=draft.topic,
            title=draft.title,
            summary=draft.summary,
            sections=draft.sections,
            revision=draft.revision + 1,
        )

    issues_text = "\n".join(
        f"- [{i.severity.upper()}] {i.section_heading or 'General'}: {i.issue}"
        for i in review.issues
    )
    suggestions_text = "\n".join(f"- {s}" for s in review.suggestions)
    draft_text = _draft_to_text(draft)

    messages = [
        {"role": "system", "content": _REVISE_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Current draft:\n{draft_text[:5000]}\n\n"
                f"Issues to fix:\n{issues_text}\n\n"
                f"Suggestions:\n{suggestions_text}"
            ),
        },
    ]

    try:
        parsed = await chat_completion_json(
            messages,
            model=cfg.llm.default_model,
            max_tokens=2048,
            temperature=0.3,
            cfg=cfg,
        )
        sections = [
            WikiSection(
                heading=str(s.get("heading", "")),
                content=str(s.get("content", "")),
                sources=list(s.get("sources", [])),
            )
            for s in parsed.get("sections", [])
        ]
        return WikiDraft(
            topic=draft.topic,
            title=str(parsed.get("title", draft.title)),
            summary=str(parsed.get("summary", draft.summary)),
            sections=sections or draft.sections,   # fallback to original sections
            revision=draft.revision + 1,
        )
    except Exception as exc:
        logger.error("Writer LLM failed, returning original draft: %s", exc)
        return WikiDraft(
            topic=draft.topic,
            title=draft.title,
            summary=draft.summary,
            sections=draft.sections,
            revision=draft.revision + 1,
        )
