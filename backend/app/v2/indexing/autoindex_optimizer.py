"""
TraceMind v2 — AutoIndex Closed-Loop Optimization (arXiv:2607.18603).

Implements Figure 1 of the AutoIndex paper:
  Current Program -> Construct Index -> Fixed Retriever Evaluation
  -> Analysis Agent (inspect failures / small-margin positives)
  -> Code/Rule Synthesis Agent (propose candidate RepresentationConfig updates)
  -> Selection Gate (retain strictly improving representation programs)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional

from app.v2.config_loader import V2Config, get_v2_config
from app.v2.indexing.representation_program import (
    RepresentationConfig,
    RepresentationProgram,
    save_representation_program,
)
from app.v2.llm_client import chat_completion_json
from app.v2.storage.bm25_store import SQLiteBM25Store
from app.v2.storage.keyword_store import KeywordDocument

logger = logging.getLogger(__name__)


@dataclass
class CorpusDocument:
    """Raw corpus document used for AutoIndex validation & optimization."""

    doc_id: str
    text: str
    title: str = ""
    topic: str = ""
    source_type: str = "document"
    source_url: str = ""


@dataclass
class ValidationExample:
    """Held-out query paired with expected relevant doc_ids."""

    query: str
    relevant_doc_ids: list[str]


@dataclass
class RetrievalMetrics:
    """Metrics produced by evaluating a representation program with fixed BM25."""

    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    composite_score: float
    failed_queries: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class FailureAnalysis:
    """Diagnosis emitted by the Analysis Agent."""

    summary: str
    patterns: list[str] = field(default_factory=list)
    missing_terms: list[str] = field(default_factory=list)


@dataclass
class AutoIndexResult:
    """Summary of an AutoIndex optimization run."""

    best_config: RepresentationConfig
    baseline_metrics: RetrievalMetrics
    best_metrics: RetrievalMetrics
    iterations: int
    improved: bool
    history: list[dict[str, Any]] = field(default_factory=list)


def _compute_ndcg(retrieved_base_ids: list[str], relevant: set[str], k: int) -> float:
    dcg = 0.0
    for idx, doc_id in enumerate(retrieved_base_ids[:k]):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(idx + 2)
    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


async def evaluate_representation(
    config: RepresentationConfig,
    corpus: list[CorpusDocument],
    validation_queries: list[ValidationExample],
    *,
    top_k: int = 10,
) -> RetrievalMetrics:
    """Build an ephemeral BM25 index using `config` and score validation queries."""
    if not validation_queries:
        return RetrievalMetrics(0.0, 0.0, 0.0, 0.0, [])

    program = RepresentationProgram(config)
    store = SQLiteBM25Store(":memory:")
    await store.initialize()
    try:
        docs_to_index: list[KeywordDocument] = []
        for doc in corpus:
            chunks = program.transform_document(
                doc.text,
                title=doc.title,
                topic=doc.topic,
                source_type=doc.source_type,
                source_url=doc.source_url or f"doc://{doc.doc_id}",
                metadata={"parent_doc_id": doc.doc_id},
            )
            for chunk in chunks:
                docs_to_index.append(
                    KeywordDocument(
                        doc_id=f"{doc.doc_id}::{chunk.chunk_index}",
                        text=chunk.represented_text,
                        title=chunk.title,
                        topic=chunk.topic,
                        keywords=chunk.keywords,
                        metadata=chunk.metadata,
                    )
                )
        await store.upsert(docs_to_index)

        recalls: list[float] = []
        mrrs: list[float] = []
        ndcgs: list[float] = []
        failures: list[dict[str, Any]] = []

        for ex in validation_queries:
            relevant = set(ex.relevant_doc_ids)
            if not relevant:
                continue
            hits = await store.search(ex.query, n_results=top_k * 2)
            # Deduplicate back to parent_doc_id preserving first appearance rank
            ordered_parent_ids: list[str] = []
            seen_parents: set[str] = set()
            for hit in hits:
                parent_id = str(hit.metadata.get("parent_doc_id") or hit.doc_id.split("::")[0])
                if parent_id not in seen_parents:
                    seen_parents.add(parent_id)
                    ordered_parent_ids.append(parent_id)

            top_parents = ordered_parent_ids[:top_k]
            hits_found = len(set(top_parents) & relevant)
            recall = hits_found / len(relevant)
            recalls.append(recall)

            rr = 0.0
            for rank_idx, pid in enumerate(top_parents, start=1):
                if pid in relevant:
                    rr = 1.0 / rank_idx
                    break
            mrrs.append(rr)
            ndcg = _compute_ndcg(top_parents, relevant, top_k)
            ndcgs.append(ndcg)

            if recall < 1.0 or rr < 0.5:
                failures.append({
                    "query": ex.query,
                    "expected": list(relevant),
                    "retrieved": top_parents[:5],
                    "recall": round(recall, 3),
                    "rr": round(rr, 3),
                })

        if not recalls:
            return RetrievalMetrics(0.0, 0.0, 0.0, 0.0, [])

        avg_recall = sum(recalls) / len(recalls)
        avg_mrr = sum(mrrs) / len(mrrs)
        avg_ndcg = sum(ndcgs) / len(ndcgs)
        composite = 0.5 * avg_recall + 0.3 * avg_ndcg + 0.2 * avg_mrr
        return RetrievalMetrics(
            recall_at_k=round(avg_recall, 4),
            mrr=round(avg_mrr, 4),
            ndcg_at_k=round(avg_ndcg, 4),
            composite_score=round(composite, 4),
            failed_queries=failures,
        )
    finally:
        await store.close()


_ANALYSIS_SYSTEM = """You are the AutoIndex Analysis Agent.
Inspect failed retrieval queries and missed target document snippets, then diagnose why lexical/BM25 retrieval missed them.
Respond ONLY with valid JSON:
{
  "summary": "<concise root cause summary>",
  "patterns": ["<pattern 1>", ...],
  "missing_terms": ["<synonym or term pair like 'k8s:kubernetes'>", ...]
}"""


async def analyze_failures(
    metrics: RetrievalMetrics,
    corpus: list[CorpusDocument],
    *,
    cfg: Optional[V2Config] = None,
) -> FailureAnalysis:
    """Inspect failed / low-margin validation queries to diagnose representation gaps."""
    if not metrics.failed_queries:
        return FailureAnalysis(summary="No retrieval failures detected.", patterns=[])

    if cfg is None:
        cfg = get_v2_config()

    doc_map = {d.doc_id: d for d in corpus}
    snippets: list[str] = []
    for fail in metrics.failed_queries[:5]:
        expected_texts = [
            f"{eid} ({doc_map[eid].title}): {doc_map[eid].text[:240]}"
            for eid in fail["expected"]
            if eid in doc_map
        ]
        snippets.append(
            f"Query: {fail['query']}\n"
            f"Retrieved: {fail['retrieved']}\n"
            f"Expected docs:\n" + "\n".join(expected_texts)
        )

    if cfg.openrouter_api_key or cfg.groq_api_key:
        try:
            parsed = await chat_completion_json(
                [
                    {"role": "system", "content": _ANALYSIS_SYSTEM},
                    {"role": "user", "content": "\n\n---\n\n".join(snippets)},
                ],
                model=cfg.llm.cheap_model,
                max_tokens=300,
                temperature=0.1,
                cfg=cfg,
            )
            return FailureAnalysis(
                summary=str(parsed.get("summary", "Lexical mismatch")),
                patterns=[str(p) for p in parsed.get("patterns", [])],
                missing_terms=[str(t) for t in parsed.get("missing_terms", [])],
            )
        except Exception as exc:
            logger.warning("AutoIndex analysis LLM failed, using heuristic: %s", exc)

    return FailureAnalysis(
        summary=f"{len(metrics.failed_queries)} queries missed top-rank retrieval.",
        patterns=["chunk_boundary_or_keyword_gap", "topic_weighting_needed"],
        missing_terms=[],
    )


_CODE_SYNTH_SYSTEM = """You are the AutoIndex Code/Representation Synthesis Agent.
Given the current RepresentationConfig and a failure analysis, propose JSON parameter updates and synonym rules to improve retrieval.
Respond ONLY with valid JSON:
{
  "max_chunk_words": <int 80..600>,
  "overlap_words": <int 16..150>,
  "topic_boost_repeat": <int 1..3>,
  "split_identifiers": true | false,
  "expand_acronyms": true | false,
  "normalize_latex": true | false,
  "synonym_rules": {"<term>": "<expanded words>"}
}"""


async def synthesize_candidates(
    current: RepresentationConfig,
    analysis: FailureAnalysis,
    *,
    cfg: Optional[V2Config] = None,
) -> list[RepresentationConfig]:
    """Generate candidate representation configs from failure diagnosis + deterministic sweep."""
    candidates: list[RepresentationConfig] = []

    if cfg is None:
        cfg = get_v2_config()

    # Deterministic structured candidates inspired by AutoIndex mutations
    base_dict = current.to_dict()
    mutations = [
        {
            "max_chunk_words": max(100, current.max_chunk_words // 2),
            "overlap_words": max(24, current.overlap_words),
            "topic_boost_repeat": min(3, current.topic_boost_repeat + 1),
        },
        {
            "max_chunk_words": min(500, int(current.max_chunk_words * 1.4)),
            "overlap_words": min(120, current.overlap_words + 20),
            "split_identifiers": True,
            "expand_acronyms": True,
        },
    ]

    # Parse any missing_terms from analysis into synonym rules
    extra_synonyms = dict(current.synonym_rules)
    for item in analysis.missing_terms:
        if ":" in item:
            k, v = item.split(":", 1)
            if k.strip() and v.strip():
                extra_synonyms[k.strip().lower()] = v.strip().lower()

    if extra_synonyms != current.synonym_rules:
        mutations.append({"synonym_rules": extra_synonyms, "topic_boost_repeat": 2})

    for idx, patch in enumerate(mutations, start=1):
        cand_dict = {**base_dict, **patch}
        cand_dict["version"] = current.version + idx
        cand_dict["program_id"] = f"autoindex_v{cand_dict['version']}"
        candidates.append(RepresentationConfig.from_dict(cand_dict))

    if cfg.openrouter_api_key or cfg.groq_api_key:
        try:
            parsed = await chat_completion_json(
                [
                    {"role": "system", "content": _CODE_SYNTH_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"Current config: {base_dict}\n"
                            f"Failure analysis: {analysis.summary}\n"
                            f"Patterns: {analysis.patterns}\n"
                            f"Missing terms: {analysis.missing_terms}"
                        ),
                    },
                ],
                model=cfg.llm.cheap_model,
                max_tokens=300,
                temperature=0.2,
                cfg=cfg,
            )
            merged_synonyms = {**extra_synonyms}
            if isinstance(parsed.get("synonym_rules"), dict):
                merged_synonyms.update({
                    str(k).lower(): str(v).lower()
                    for k, v in parsed["synonym_rules"].items()
                })
            llm_dict = {
                **base_dict,
                "max_chunk_words": max(80, min(600, int(parsed.get("max_chunk_words", current.max_chunk_words)))),
                "overlap_words": max(16, min(150, int(parsed.get("overlap_words", current.overlap_words)))),
                "topic_boost_repeat": max(1, min(3, int(parsed.get("topic_boost_repeat", current.topic_boost_repeat)))),
                "split_identifiers": bool(parsed.get("split_identifiers", current.split_identifiers)),
                "expand_acronyms": bool(parsed.get("expand_acronyms", current.expand_acronyms)),
                "normalize_latex": bool(parsed.get("normalize_latex", current.normalize_latex)),
                "synonym_rules": merged_synonyms,
                "version": current.version + len(candidates) + 1,
            }
            llm_dict["program_id"] = f"autoindex_v{llm_dict['version']}"
            candidates.insert(0, RepresentationConfig.from_dict(llm_dict))
        except Exception as exc:
            logger.warning("AutoIndex code synthesis LLM failed, using deterministic mutations: %s", exc)

    return candidates


async def run_autoindex_loop(
    corpus: list[CorpusDocument],
    validation_queries: list[ValidationExample],
    *,
    initial_config: Optional[RepresentationConfig] = None,
    max_iterations: int = 2,
    top_k: int = 10,
    persist_db_path: Optional[str] = None,
    cfg: Optional[V2Config] = None,
) -> AutoIndexResult:
    """
    Execute the closed-loop AutoIndex optimization pipeline and return the best
    strictly-improving RepresentationConfig.
    """
    if cfg is None:
        cfg = get_v2_config()

    incumbent = initial_config or RepresentationConfig()
    baseline = await evaluate_representation(incumbent, corpus, validation_queries, top_k=top_k)
    best_metrics = baseline
    history: list[dict[str, Any]] = []
    improved = False

    for step in range(1, max_iterations + 1):
        if not best_metrics.failed_queries and best_metrics.composite_score >= 0.9999:
            break
        analysis = await analyze_failures(best_metrics, corpus, cfg=cfg)
        candidates = await synthesize_candidates(incumbent, analysis, cfg=cfg)

        step_improved = False
        for cand in candidates:
            cand_metrics = await evaluate_representation(cand, corpus, validation_queries, top_k=top_k)
            history.append({
                "iteration": step,
                "program_id": cand.program_id,
                "composite_score": cand_metrics.composite_score,
                "recall_at_k": cand_metrics.recall_at_k,
                "ndcg_at_k": cand_metrics.ndcg_at_k,
                "accepted": cand_metrics.composite_score > best_metrics.composite_score + 1e-6,
            })
            if cand_metrics.composite_score > best_metrics.composite_score + 1e-6:
                incumbent = cand
                best_metrics = cand_metrics
                improved = True
                step_improved = True

        if not step_improved or not best_metrics.failed_queries:
            break

    if persist_db_path and (improved or not initial_config):
        await save_representation_program(persist_db_path, incumbent, score=best_metrics.composite_score)

    return AutoIndexResult(
        best_config=incumbent,
        baseline_metrics=baseline,
        best_metrics=best_metrics,
        iterations=len(history),
        improved=improved,
        history=history,
    )
