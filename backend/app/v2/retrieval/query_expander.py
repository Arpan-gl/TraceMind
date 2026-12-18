"""
TraceMind v2 — Query Expansion & Decomposition (Pipeline Stage 2).

Expands an analyzed query into multiple retrieval-ready sub-queries, lexical
terms (for BM25), and graph entity seeds (for GraphStore traversal).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from app.v2.config_loader import V2Config, get_v2_config
from app.v2.llm_client import chat_completion_json
from app.v2.retrieval.query_understanding import QueryAnalysis

logger = logging.getLogger(__name__)

_EXPAND_SYSTEM = """You are a Query Expansion & Decomposition agent for hybrid search (Vector + Knowledge Graph + BM25).
Given a user query and extracted entities, produce JSON:
{
  "sub_queries": ["<focused query 1>", "<focused query 2>", ...],
  "lexical_terms": ["<keyword/acronym 1>", ...],
  "graph_entities": ["<entity or topic name 1>", ...]
}
Rules:
- Generate 2 to 4 distinct sub_queries covering decomposed aspects or phrasing variants.
- Include exact acronyms, technical identifiers, and synonyms in lexical_terms for BM25.
- List core concepts/topics/entities in graph_entities for knowledge graph traversal."""


@dataclass
class ExpandedQuery:
    original: str
    sub_queries: list[str] = field(default_factory=list)
    lexical_terms: list[str] = field(default_factory=list)
    graph_entities: list[str] = field(default_factory=list)


def _heuristic_expand(analysis: QueryAnalysis) -> ExpandedQuery:
    sub_queries = [analysis.normalized_query]
    if analysis.key_entities:
        joined = " ".join(analysis.key_entities[:4])
        if joined.lower() != analysis.normalized_query.lower():
            sub_queries.append(joined)
    # Split compound questions on "and" / "vs" for decomposition
    lower = analysis.normalized_query.lower()
    if " and " in lower and len(analysis.normalized_query.split()) > 5:
        parts = [p.strip(" ?.") for p in analysis.normalized_query.split(" and ") if p.strip()]
        sub_queries.extend(parts[:2])

    seen: set[str] = set()
    unique_queries: list[str] = []
    for q in sub_queries:
        ql = q.lower().strip()
        if ql and ql not in seen:
            seen.add(ql)
            unique_queries.append(q.strip())

    return ExpandedQuery(
        original=analysis.original_query,
        sub_queries=unique_queries[:4],
        lexical_terms=list(analysis.key_entities),
        graph_entities=list(analysis.key_entities),
    )


async def expand_query(
    analysis: QueryAnalysis,
    *,
    cfg: Optional[V2Config] = None,
) -> ExpandedQuery:
    """Decompose and expand the query for Vector, Graph, and BM25 retrievers."""
    if cfg is None:
        cfg = get_v2_config()

    heuristic = _heuristic_expand(analysis)

    # Skip LLM expansion for simple chat greetings
    if analysis.intent == "chat" and len(analysis.normalized_query.split()) <= 5:
        return heuristic

    if cfg.openrouter_api_key or cfg.groq_api_key:
        try:
            parsed = await chat_completion_json(
                [
                    {"role": "system", "content": _EXPAND_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"Query: {analysis.normalized_query}\n"
                            f"Intent: {analysis.intent}\n"
                            f"Entities: {analysis.key_entities}\n"
                            f"Constraints: {analysis.topic_constraints}"
                        ),
                    },
                ],
                model=cfg.llm.cheap_model,
                max_tokens=256,
                temperature=0.2,
                cfg=cfg,
            )
            raw_subs = [str(s).strip() for s in parsed.get("sub_queries", []) if str(s).strip()]
            combined_subs = [analysis.normalized_query, *raw_subs]
            dedup_subs: list[str] = []
            seen: set[str] = set()
            for q in combined_subs:
                if q.lower() not in seen:
                    seen.add(q.lower())
                    dedup_subs.append(q)

            lex = [str(t).strip() for t in parsed.get("lexical_terms", []) if str(t).strip()]
            ents = [str(e).strip() for e in parsed.get("graph_entities", []) if str(e).strip()]

            return ExpandedQuery(
                original=analysis.original_query,
                sub_queries=dedup_subs[:4] or heuristic.sub_queries,
                lexical_terms=lex or heuristic.lexical_terms,
                graph_entities=ents or heuristic.graph_entities,
            )
        except Exception as exc:
            logger.warning("QueryExpander LLM failed, using heuristic: %s", exc)

    return heuristic
