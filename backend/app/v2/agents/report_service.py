"""
TraceMind v2 — Report Service (Agent #12, AGENTS.md §12)

Input:  final WikiDraft + ResearchPlan + all SourceResults
Output: ResearchReport(title, executive_summary, sections, references, metadata)

The report is the final user-facing artifact from a deep research run.
It is richer than the wiki page — includes an executive summary, key findings,
methodology notes, and a structured reference list.

Model: default tier (cfg.llm.default_model)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from app.v2.agents.research_planner import ResearchPlan
from app.v2.agents.wiki_generator import WikiDraft
from app.v2.config_loader import V2Config, get_v2_config
from app.v2.llm_client import chat_completion_json
from app.v2.sources.source_adapter import SourceResult

logger = logging.getLogger(__name__)

MAX_REFS = 20   # cap on reference list length


# ---------------------------------------------------------------------------
# Output types
# ---------------------------------------------------------------------------

@dataclass
class Reference:
    url: str
    title: str
    source_type: str   # "web" | "github" | "paper"
    snippet: str       # first 200 chars of snippet


@dataclass
class ReportSection:
    heading: str
    content: str


@dataclass
class ResearchReport:
    topic: str
    title: str
    executive_summary: str
    key_findings: list[str]
    sections: list[ReportSection]
    references: list[Reference]
    generated_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )
    revision_rounds: int = 0
    # raw markdown for easy display/export
    markdown: str = ""


# ---------------------------------------------------------------------------
# Markdown renderer
# ---------------------------------------------------------------------------

def _to_markdown(report: ResearchReport) -> str:
    lines = [
        f"# {report.title}",
        "",
        f"**Topic:** {report.topic}",
        f"**Generated:** {report.generated_at}",
        "",
        "## Executive Summary",
        report.executive_summary,
        "",
        "## Key Findings",
    ]
    for i, finding in enumerate(report.key_findings, 1):
        lines.append(f"{i}. {finding}")
    lines.append("")

    for section in report.sections:
        lines.append(f"## {section.heading}")
        lines.append(section.content)
        lines.append("")

    lines.append("## References")
    for ref in report.references:
        lines.append(f"- [{ref.title}]({ref.url}) ({ref.source_type})")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_REPORT_SYSTEM = """You are a research report writer producing a professional research report.

Given a research topic, a wiki article, and a list of sub-questions that were investigated,
produce a structured research report.

Respond ONLY with valid JSON:
{
  "title": "<descriptive report title>",
  "executive_summary": "<3-5 sentence executive summary>",
  "key_findings": ["<finding 1>", "<finding 2>", ...],
  "sections": [
    {"heading": "<heading>", "content": "<content>"}
  ]
}

Rules:
- key_findings should be 3-5 concise, specific findings from the research.
- sections should expand on the wiki content with analytical commentary.
- Use professional, clear prose.
- Reference the source wiki sections where relevant.
- Do NOT include a references section — that is added programmatically."""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def generate_report(
    topic: str,
    wiki: WikiDraft,
    plan: ResearchPlan,
    sources: list[SourceResult],
    *,
    cfg: Optional[V2Config] = None,
) -> ResearchReport:
    """
    Generate a ResearchReport from a finalized WikiDraft.

    Falls back to a minimal report (wiki content as-is) if LLM fails.
    """
    if cfg is None:
        cfg = get_v2_config()

    # Build context from wiki + sub-questions
    wiki_text = f"Title: {wiki.title}\nSummary: {wiki.summary}\n\n"
    for s in wiki.sections:
        wiki_text += f"## {s.heading}\n{s.content}\n\n"

    sub_q_text = "\n".join(f"- {q}" for q in plan.sub_questions)

    messages = [
        {"role": "system", "content": _REPORT_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Research topic: {topic}\n\n"
                f"Sub-questions investigated:\n{sub_q_text}\n\n"
                f"Wiki article:\n{wiki_text[:5000]}"
            ),
        },
    ]

    # Build reference list from sources (deduplicated, capped)
    seen_urls: set[str] = set()
    references: list[Reference] = []
    for src in sources:
        if src.url and src.url not in seen_urls and len(references) < MAX_REFS:
            seen_urls.add(src.url)
            references.append(Reference(
                url=src.url,
                title=src.title or src.url,
                source_type=src.source_type,
                snippet=src.snippet[:200],
            ))

    try:
        parsed = await chat_completion_json(
            messages,
            model=cfg.llm.default_model,
            max_tokens=2048,
            temperature=0.3,
            cfg=cfg,
        )

        sections = [
            ReportSection(
                heading=str(s.get("heading", "")),
                content=str(s.get("content", "")),
            )
            for s in parsed.get("sections", [])
        ]
        key_findings = [str(f) for f in parsed.get("key_findings", []) if f]

        report = ResearchReport(
            topic=topic,
            title=str(parsed.get("title", wiki.title)),
            executive_summary=str(parsed.get("executive_summary", wiki.summary)),
            key_findings=key_findings,
            sections=sections,
            references=references,
            revision_rounds=wiki.revision,
        )

    except Exception as exc:
        logger.error("Report Service LLM failed, using wiki as fallback: %s", exc)
        # Minimal fallback: wiki content directly
        sections = [
            ReportSection(heading=s.heading, content=s.content)
            for s in wiki.sections
        ]
        report = ResearchReport(
            topic=topic,
            title=wiki.title,
            executive_summary=wiki.summary or "(report generation failed)",
            key_findings=[],
            sections=sections,
            references=references,
            revision_rounds=wiki.revision,
        )

    report.markdown = _to_markdown(report)
    return report
