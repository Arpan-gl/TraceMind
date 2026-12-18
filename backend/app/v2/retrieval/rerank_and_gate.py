"""
TraceMind v2 — Deduplication, Cross-Encoder Reranker, Evidence Selection &
Sufficiency Gate (Pipeline Stages 5-8).
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from app.v2.config_loader import V2Config, get_v2_config
from app.v2.llm_client import chat_completion_json
from app.v2.retrieval.query_expander import ExpandedQuery
from app.v2.retrieval.query_understanding import QueryAnalysis
from app.v2.retrieval.rrf_fusion import FusedCandidate

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Stage 5: Deduplication
# ---------------------------------------------------------------------------

def _normalize_for_hash(text: str) -> str:
    # Strip topic header bracket prefix before hashing body content
    stripped = re.sub(r"^\[[^\]]+\]\s*", "", text or "")
    return re.sub(r"\W+", " ", stripped.lower()).strip()


def _jaccard_tokens(a: str, b: str) -> float:
    ta = set(a.split())
    tb = set(b.split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def deduplicate_candidates(
    candidates: list[FusedCandidate],
    *,
    near_dup_threshold: float = 0.88,
) -> list[FusedCandidate]:
    """
    Deduplicate fused candidates by doc_id, normalized content hash, and
    high-overlap Jaccard near-duplicates, merging provenance channels.
    """
    kept: list[FusedCandidate] = []
    seen_hashes: dict[str, FusedCandidate] = {}
    kept_norms: list[str] = []

    for cand in candidates:
        norm = _normalize_for_hash(cand.text)
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16] if norm else cand.doc_id

        if digest in seen_hashes:
            existing = seen_hashes[digest]
            for ch in cand.channels:
                if ch not in existing.channels:
                    existing.channels.append(ch)
            existing.rrf_score = max(existing.rrf_score, cand.rrf_score)
            existing.best_raw_score = max(existing.best_raw_score, cand.best_raw_score)
            if cand.graph_context and not existing.graph_context:
                existing.graph_context = cand.graph_context
            continue

        # Near-duplicate check against already-kept items
        is_near_dup = False
        if norm:
            for idx, prev_norm in enumerate(kept_norms):
                if _jaccard_tokens(norm, prev_norm) >= near_dup_threshold:
                    existing = kept[idx]
                    for ch in cand.channels:
                        if ch not in existing.channels:
                            existing.channels.append(ch)
                    existing.rrf_score = max(existing.rrf_score, cand.rrf_score)
                    is_near_dup = True
                    break
        if is_near_dup:
            continue

        seen_hashes[digest] = cand
        kept.append(cand)
        kept_norms.append(norm)

    return kept


# ---------------------------------------------------------------------------
# Stage 6: Cross-Encoder Reranker
# ---------------------------------------------------------------------------

@dataclass
class RerankedCandidate:
    candidate: FusedCandidate
    cross_score: float       # 0..1 pairwise relevance
    final_score: float       # combined cross + RRF + channel bonus
    rationale: str = ""


def _lexical_cross_signal(query: str, entities: list[str], cand: FusedCandidate) -> float:
    q_tokens = {t for t in re.findall(r"[a-z0-9_]{2,}", query.lower())}
    c_text = f"{cand.title} {cand.topic} {cand.text} {cand.graph_context}".lower()
    c_tokens = set(re.findall(r"[a-z0-9_]{2,}", c_text))

    if not q_tokens:
        return cand.best_raw_score

    overlap = len(q_tokens & c_tokens) / len(q_tokens)
    entity_bonus = 0.0
    if entities:
        matched_ents = sum(1 for e in entities if e.lower() in c_text)
        entity_bonus = 0.2 * (matched_ents / len(entities))
    channel_bonus = min(0.15, 0.05 * max(0, len(cand.channels) - 1))
    return min(1.0, 0.55 * overlap + 0.25 * cand.best_raw_score + entity_bonus + channel_bonus)


_RERANK_SYSTEM = """You are a Cross-Encoder relevance reranker.
Given a user query and numbered evidence passages, score how well each passage directly helps answer the query on a scale of 0.0 to 1.0.
Respond ONLY with valid JSON:
{"scores": [<float 0..1>, ...]}
The scores list must have the exact same length as the passages."""


async def rerank_candidates(
    query: str,
    candidates: list[FusedCandidate],
    *,
    entities: Optional[list[str]] = None,
    max_to_rerank: int = 18,
    cfg: Optional[V2Config] = None,
) -> list[RerankedCandidate]:
    """Score query-evidence pairs with an LLM Cross-Encoder + deterministic cross signal."""
    if not candidates:
        return []
    if cfg is None:
        cfg = get_v2_config()

    ents = entities or []
    subset = candidates[:max_to_rerank]
    priors = [_lexical_cross_signal(query, ents, c) for c in subset]
    llm_scores: Optional[list[float]] = None

    if cfg.openrouter_api_key or cfg.groq_api_key:
        passages_str = "\n\n".join(
            f"[{i + 1}] ({c.source_type} | {c.title or c.topic}): {c.text[:420]}"
            for i, c in enumerate(subset)
        )
        try:
            parsed = await chat_completion_json(
                [
                    {"role": "system", "content": _RERANK_SYSTEM},
                    {"role": "user", "content": f"Query: {query}\n\nPassages:\n{passages_str}"},
                ],
                model=cfg.llm.cheap_model,
                max_tokens=256,
                temperature=0.0,
                cfg=cfg,
            )
            raw_scores = parsed.get("scores", [])
            if isinstance(raw_scores, list) and len(raw_scores) > 0:
                padded = (list(raw_scores) + [0.5] * len(subset))[: len(subset)]
                llm_scores = [max(0.0, min(1.0, float(s))) for s in padded]
        except Exception as exc:
            logger.warning("CrossEncoder LLM reranker failed, using deterministic signal: %s", exc)

    reranked: list[RerankedCandidate] = []
    for idx, cand in enumerate(subset):
        prior = priors[idx]
        cross = llm_scores[idx] if llm_scores is not None else prior
        rrf_norm = min(1.0, cand.rrf_score * 15.0)
        final = 0.65 * cross + 0.25 * prior + 0.10 * rrf_norm
        reranked.append(
            RerankedCandidate(
                candidate=cand,
                cross_score=round(cross, 4),
                final_score=round(min(1.0, final), 4),
                rationale="llm+prior" if llm_scores is not None else "lexical+graph_prior",
            )
        )

    reranked.sort(key=lambda r: -r.final_score)
    return reranked


# ---------------------------------------------------------------------------
# Stage 7: Evidence Selection
# ---------------------------------------------------------------------------

def select_evidence(
    reranked: list[RerankedCandidate],
    *,
    max_items: int = 8,
    max_chars: int = 7000,
    max_per_source: int = 3,
    min_score: float = 0.20,
) -> list[RerankedCandidate]:
    """Select diverse, high-scoring evidence within context token/char budget."""
    selected: list[RerankedCandidate] = []
    source_counts: dict[str, int] = {}
    total_chars = 0

    for item in reranked:
        if item.final_score < min_score and selected:
            continue
        source_key = item.candidate.source_url or item.candidate.title or item.candidate.doc_id
        if source_counts.get(source_key, 0) >= max_per_source:
            continue
        entry_len = len(item.candidate.text) + len(item.candidate.graph_context) + 80
        if selected and total_chars + entry_len > max_chars:
            continue

        selected.append(item)
        source_counts[source_key] = source_counts.get(source_key, 0) + 1
        total_chars += entry_len
        if len(selected) >= max_items:
            break

    return selected


# ---------------------------------------------------------------------------
# Stage 8: Evidence Sufficiency Gate
# ---------------------------------------------------------------------------

@dataclass
class SufficiencyDecision:
    sufficient: bool
    confidence: float
    coverage: float
    missing_aspects: list[str] = field(default_factory=list)
    reason: str = ""


_SUFFICIENCY_SYSTEM = """You are an Evidence Sufficiency Gate.
Decide whether the provided retrieved evidence is sufficient to give an accurate, grounded answer to the user query.
Respond ONLY with valid JSON:
{
  "sufficient": true | false,
  "confidence": <0.0-1.0>,
  "missing_aspects": ["<missing aspect if not sufficient>", ...],
  "reason": "<one sentence>"
}"""


async def assess_sufficiency(
    analysis: QueryAnalysis,
    expanded: ExpandedQuery,
    evidence: list[RerankedCandidate],
    *,
    min_score_threshold: float = 0.42,
    cfg: Optional[V2Config] = None,
) -> SufficiencyDecision:
    """
    Determine whether local hybrid evidence is sufficient to answer directly
    (Chat Agent) or needs additional external retrieval / KARL research loop.
    """
    if cfg is None:
        cfg = get_v2_config()

    # Pure greeting / chit-chat never needs external research
    if analysis.intent == "chat" and not analysis.study_memory_focus:
        return SufficiencyDecision(
            sufficient=True,
            confidence=0.95,
            coverage=1.0,
            reason="Conversational query does not require external research.",
        )

    if not evidence:
        return SufficiencyDecision(
            sufficient=False,
            confidence=0.0,
            coverage=0.0,
            missing_aspects=expanded.sub_queries or [analysis.normalized_query],
            reason="No local evidence found across Vector, Graph, or BM25 stores.",
        )

    top_score = evidence[0].final_score
    combined_text = " ".join(
        f"{e.candidate.title} {e.candidate.topic} {e.candidate.text} {e.candidate.graph_context}".lower()
        for e in evidence
    )
    entities = analysis.key_entities or expanded.graph_entities
    if entities:
        covered = sum(1 for ent in entities if ent.lower() in combined_text)
        coverage = covered / len(entities)
    else:
        coverage = 1.0 if top_score >= min_score_threshold else 0.5

    # Explicit deep research intent with weak local coverage -> trigger research
    if analysis.requires_fresh_research and (top_score < 0.75 or len(evidence) < 3):
        return SufficiencyDecision(
            sufficient=False,
            confidence=top_score,
            coverage=coverage,
            missing_aspects=expanded.sub_queries[:3],
            reason="Deep research requested and local corpus does not fully cover fresh external evidence.",
        )

    if top_score < min_score_threshold:
        missing = [e for e in entities if e.lower() not in combined_text] or [analysis.normalized_query]
        return SufficiencyDecision(
            sufficient=False,
            confidence=top_score,
            coverage=coverage,
            missing_aspects=missing,
            reason=f"Top evidence score ({top_score:.2f}) is below threshold ({min_score_threshold:.2f}).",
        )

    # Strong deterministic pass when top_score and coverage are clearly high
    if top_score >= 0.65 and coverage >= 0.6:
        return SufficiencyDecision(
            sufficient=True,
            confidence=top_score,
            coverage=coverage,
            reason="High cross-encoder score and entity coverage across retrieved evidence.",
        )

    # Borderline check with LLM verifier if configured
    if cfg.openrouter_api_key or cfg.groq_api_key:
        ev_preview = "\n".join(
            f"- [{e.final_score:.2f}] {e.candidate.title}: {e.candidate.text[:260]}"
            for e in evidence[:5]
        )
        try:
            parsed = await chat_completion_json(
                [
                    {"role": "system", "content": _SUFFICIENCY_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"Query: {analysis.normalized_query}\n"
                            f"Required entities: {entities}\n\n"
                            f"Retrieved evidence:\n{ev_preview}"
                        ),
                    },
                ],
                model=cfg.llm.cheap_model,
                max_tokens=200,
                temperature=0.0,
                cfg=cfg,
            )
            suff = bool(parsed.get("sufficient", top_score >= min_score_threshold))
            conf = max(0.0, min(1.0, float(parsed.get("confidence", top_score))))
            missing = [str(m) for m in parsed.get("missing_aspects", []) if str(m).strip()]
            return SufficiencyDecision(
                sufficient=suff,
                confidence=conf,
                coverage=coverage,
                missing_aspects=missing if not suff else [],
                reason=str(parsed.get("reason", "LLM sufficiency verification")),
            )
        except Exception as exc:
            logger.warning("SufficiencyGate LLM failed, using deterministic threshold: %s", exc)

    is_suff = top_score >= min_score_threshold and coverage >= 0.4
    missing = [e for e in entities if e.lower() not in combined_text] if not is_suff else []
    return SufficiencyDecision(
        sufficient=is_suff,
        confidence=top_score,
        coverage=coverage,
        missing_aspects=missing,
        reason="Deterministic sufficiency evaluation.",
    )
