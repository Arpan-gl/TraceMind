"""
TraceMind v2 — Query Understanding (Pipeline Stage 1).

Analyzes the raw user query (plus recent conversation history) to extract:
  - normalized_query
  - intent ("study_recall" | "chat" | "wiki_query" | "deep_research")
  - key_entities & topic_constraints
  - study_memory_focus (True when user asks about previously studied topics)
  - is_ambiguous / clarification_question
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Literal, Optional

from app.v2.config_loader import V2Config, get_v2_config
from app.v2.llm_client import chat_completion_json

logger = logging.getLogger(__name__)

QueryIntent = Literal["study_recall", "chat", "wiki_query", "deep_research"]

_STUDY_RECALL_RE = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bwhat did (i|we) study\b",
        r"\btopics? (i|we) studied\b",
        r"\bmy (notes|study|graph|documents|uploads)\b",
        r"\bfrom (my|our|earlier|previous|past) (chat|chats|session|sessions|study|notes)\b",
        r"\bremind me\b",
        r"\brecall\b",
        r"\baccording to (what i|my)\b",
    )
]

_DEEP_RESEARCH_RE = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bdeep research\b",
        r"\bdeep dive\b",
        r"\bcomprehensive\b",
        r"\bwrite a report\b",
        r"\blatest research\b",
        r"\bstate of the art\b",
        r"\binvestigate\b",
        r"\bsurvey\b",
    )
]

_CHAT_RE = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"^(hi|hello|hey|hiya|yo|sup|thanks|thank you|ok|okay|bye|goodbye)\b",
        r"^(how are you|good morning|good afternoon|good evening|what'?s up)\b",
    )
]

_STOP_ENTITIES = frozenset({
    "What", "How", "Why", "When", "Where", "Who", "Which", "Explain", "Tell",
    "Define", "Compare", "Research", "Study", "Please", "Can", "Could", "Did",
    "Does", "The", "This", "That", "About", "From", "Into", "With",
})


@dataclass
class QueryAnalysis:
    original_query: str
    normalized_query: str
    intent: QueryIntent
    key_entities: list[str] = field(default_factory=list)
    topic_constraints: list[str] = field(default_factory=list)
    study_memory_focus: bool = False
    requires_fresh_research: bool = False
    is_ambiguous: bool = False
    clarification_question: str = ""
    confidence: float = 0.85


def _extract_heuristic_entities(query: str) -> list[str]:
    """Extract capitalized terms, acronyms, and quoted phrases without an LLM."""
    entities: list[str] = []
    # Quoted spans
    for m in re.findall(r'"([^"]+)"|\'([^\']+)\'', query):
        val = (m[0] or m[1]).strip()
        if val:
            entities.append(val)
    # Acronyms / technical tokens
    for tok in re.findall(r"\b[A-Z][A-Za-z0-9_+-]{1,}\b", query):
        if tok not in _STOP_ENTITIES and tok not in entities:
            entities.append(tok)
    # Fallback meaningful lowercase keywords if none found
    if not entities:
        words = [
            w for w in re.findall(r"[A-Za-z0-9_]{4,}", query)
            if w.capitalize() not in _STOP_ENTITIES
        ]
        entities.extend(words[:5])
    return entities[:8]


_UNDERSTAND_SYSTEM = """You are a Query Understanding module for an AI study and research assistant.
Analyze the user query and respond ONLY with valid JSON:
{
  "normalized_query": "<clean standalone search query>",
  "intent": "study_recall" | "chat" | "wiki_query" | "deep_research",
  "key_entities": ["<entity 1>", ...],
  "topic_constraints": ["<constraint 1>", ...],
  "study_memory_focus": true | false,
  "requires_fresh_research": true | false,
  "is_ambiguous": true | false,
  "clarification_question": "<short question if ambiguous else empty string>"
}

Rules:
- Use "study_recall" if the user refers to previously studied topics, notes, documents, or earlier chats.
- Use "deep_research" ONLY if the user explicitly wants an exhaustive report, survey, or latest external research.
- Set is_ambiguous=true ONLY for 1-2 word underspecified queries like "ML" or "agents"."""


async def understand_query(
    query: str,
    history: Optional[list[dict]] = None,
    *,
    cfg: Optional[V2Config] = None,
) -> QueryAnalysis:
    """Understand user query intent, entities, and study-memory constraints."""
    if cfg is None:
        cfg = get_v2_config()

    clean = re.sub(r"\s+", " ", (query or "").strip())
    heuristic_entities = _extract_heuristic_entities(clean)

    # Fast-path deterministic checks
    if any(p.search(clean) for p in _CHAT_RE) and len(clean.split()) <= 5:
        return QueryAnalysis(
            original_query=query,
            normalized_query=clean,
            intent="chat",
            key_entities=heuristic_entities,
            confidence=0.95,
        )

    study_focus = any(p.search(clean) for p in _STUDY_RECALL_RE)
    if study_focus:
        return QueryAnalysis(
            original_query=query,
            normalized_query=clean,
            intent="study_recall",
            key_entities=heuristic_entities,
            study_memory_focus=True,
            confidence=0.92,
        )

    deep_focus = any(p.search(clean) for p in _DEEP_RESEARCH_RE)
    if deep_focus:
        return QueryAnalysis(
            original_query=query,
            normalized_query=clean,
            intent="deep_research",
            key_entities=heuristic_entities,
            requires_fresh_research=True,
            confidence=0.90,
        )

    if cfg.openrouter_api_key or cfg.groq_api_key:
        history_snippet = ""
        if history:
            recent = history[-4:]
            history_snippet = "\n".join(
                f"{m.get('role', 'user')}: {str(m.get('content', ''))[:160]}"
                for m in recent
            )
        try:
            parsed = await chat_completion_json(
                [
                    {"role": "system", "content": _UNDERSTAND_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"Recent history:\n{history_snippet or '(none)'}\n\n"
                            f"Query: {clean}"
                        ),
                    },
                ],
                model=cfg.llm.cheap_model,
                max_tokens=256,
                temperature=0.0,
                cfg=cfg,
            )
            intent_raw = str(parsed.get("intent", "wiki_query"))
            intent: QueryIntent = (
                intent_raw
                if intent_raw in {"study_recall", "chat", "wiki_query", "deep_research"}
                else "wiki_query"
            )
            entities = [str(e).strip() for e in parsed.get("key_entities", []) if str(e).strip()]
            return QueryAnalysis(
                original_query=query,
                normalized_query=str(parsed.get("normalized_query") or clean),
                intent=intent,
                key_entities=entities or heuristic_entities,
                topic_constraints=[str(c).strip() for c in parsed.get("topic_constraints", []) if str(c).strip()],
                study_memory_focus=bool(parsed.get("study_memory_focus", intent == "study_recall")),
                requires_fresh_research=bool(parsed.get("requires_fresh_research", intent == "deep_research")),
                is_ambiguous=bool(parsed.get("is_ambiguous", False)),
                clarification_question=str(parsed.get("clarification_question", "")),
                confidence=0.88,
            )
        except Exception as exc:
            logger.warning("QueryUnderstanding LLM failed, using heuristic: %s", exc)

    return QueryAnalysis(
        original_query=query,
        normalized_query=clean,
        intent="wiki_query",
        key_entities=heuristic_entities,
        confidence=0.75,
    )
