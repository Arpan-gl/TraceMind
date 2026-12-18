"""
TraceMind v2 — Cross-Chat Study Memory Ingestor.

Solves the cross-tab / new-chat context loss:
Whenever a user studies or discusses a topic in ANY conversation (v1 chat or
v2 query/voice), this module extracts the studied topic, concepts, and
relations, transforms the exchange through the active AutoIndex Representation
Program, and persists it across:
  1. GraphStore (Topic + Concept/Technology/Paper nodes + RELATED_TO/PART_OF edges)
  2. VectorStore (Chroma embeddings tagged with user_id & topic)
  3. KeywordStore (SQLiteBM25Store tagged with user_id & topic)

Any subsequent new chat or tab immediately retrieves all studied topics!
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from app.v2.config_loader import V2Config, get_v2_config
from app.v2.indexing.representation_program import (
    RepresentationProgram,
    load_active_representation_program,
)
from app.v2.llm_client import chat_completion_json
from app.v2.storage.graph_store import (
    EDGE_TYPES,
    NODE_TYPES,
    Edge,
    GraphStore,
    Node,
)
from app.v2.storage.keyword_store import KeywordDocument, KeywordStore
from app.v2.storage.vector_store import VectorDocument, VectorStore

logger = logging.getLogger(__name__)

_TRIVIAL_RE = re.compile(r"^(hi|hello|hey|ok|okay|thanks|thank you|bye|yes|no)[!.\s]*$", re.IGNORECASE)

_STUDY_EXTRACT_SYSTEM = """You are a Study Knowledge Graph Extractor.
Given a user's study question and assistant's answer, extract:
1. main_topic: short canonical topic title (2-5 words)
2. summary: 1-2 sentence study takeaway
3. concepts: list of 2-6 key concepts/technologies/entities with types and relations

Respond ONLY with valid JSON:
{
  "main_topic": "<topic>",
  "summary": "<1-2 sentence takeaway>",
  "entities": [
    {"label": "<name>", "type": "Concept|Technology|Paper|Person|Organization|Event"}
  ],
  "relations": [
    {"source": "<entity label>", "relation": "RELATED_TO|PART_OF|USED_IN|CREATED_BY|CONTRASTS_WITH", "target": "<entity label>"}
  ]
}"""


@dataclass
class StudyIngestionResult:
    skipped: bool = False
    topic: str = ""
    nodes_added: int = 0
    edges_added: int = 0
    chunks_indexed: int = 0
    entities: list[str] = field(default_factory=list)


def _slug_id(prefix: str, text: str) -> str:
    digest = hashlib.sha256(text.lower().strip().encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _heuristic_extract(question: str, answer: str) -> tuple[str, str, list[tuple[str, str]]]:
    caps = re.findall(r"\b[A-Z][A-Za-z0-9_+-]{1,}\b", f"{question} {answer[:300]}")
    stop = {"What", "How", "Why", "When", "Where", "Explain", "Tell", "The", "This", "That", "Study"}
    entities: list[tuple[str, str]] = []
    seen: set[str] = set()
    for term in caps:
        if term in stop or term.lower() in seen:
            continue
        seen.add(term.lower())
        entities.append((term, "Concept"))
    if not entities:
        words = [w for w in re.findall(r"[A-Za-z0-9_]{4,}", question) if w.capitalize() not in stop]
        for w in words[:4]:
            entities.append((w, "Concept"))
    topic = " ".join(e[0] for e in entities[:3]) or question[:48].strip()
    summary = answer.strip().replace("\n", " ")[:240]
    return topic, summary, entities[:6]


class StudyMemoryIngestor:
    """Persists studied chat exchanges into Graph + Vector + BM25 stores."""

    @staticmethod
    async def ingest_study_turn(
        *,
        user_query: str,
        assistant_answer: str,
        graph_store: GraphStore,
        vector_store: VectorStore,
        keyword_store: Optional[KeywordStore] = None,
        user_id: str = "",
        conversation_id: str = "",
        topic_hint: str = "",
        cfg: Optional[V2Config] = None,
    ) -> StudyIngestionResult:
        q_clean = (user_query or "").strip()
        a_clean = (assistant_answer or "").strip()
        if (
            not q_clean
            or not a_clean
            or _TRIVIAL_RE.match(q_clean)
            or len(q_clean) + len(a_clean) < 35
            or "encountered an error" in a_clean.lower()
        ):
            return StudyIngestionResult(skipped=True)

        if cfg is None:
            cfg = get_v2_config()

        main_topic, summary, entities_typed = _heuristic_extract(q_clean, a_clean)
        if topic_hint:
            main_topic = topic_hint
        relations_raw: list[tuple[str, str, str]] = []

        if cfg.openrouter_api_key or cfg.groq_api_key:
            try:
                parsed = await chat_completion_json(
                    [
                        {"role": "system", "content": _STUDY_EXTRACT_SYSTEM},
                        {
                            "role": "user",
                            "content": f"User asked: {q_clean[:500]}\n\nAssistant explained: {a_clean[:1600]}",
                        },
                    ],
                    model=cfg.llm.cheap_model,
                    max_tokens=320,
                    temperature=0.1,
                    cfg=cfg,
                )
                main_topic = str(parsed.get("main_topic") or main_topic).strip()[:80]
                summary = str(parsed.get("summary") or summary).strip()[:300]
                extracted_ents: list[tuple[str, str]] = []
                for ent in parsed.get("entities", []):
                    label = str(ent.get("label", "")).strip()
                    etype = str(ent.get("type", "Concept")).strip()
                    if etype not in NODE_TYPES:
                        etype = "Concept"
                    if label:
                        extracted_ents.append((label, etype))
                if extracted_ents:
                    entities_typed = extracted_ents[:6]
                for rel in parsed.get("relations", []):
                    src = str(rel.get("source", "")).strip()
                    rtype = str(rel.get("relation", "RELATED_TO")).strip()
                    tgt = str(rel.get("target", "")).strip()
                    if rtype not in EDGE_TYPES:
                        rtype = "RELATED_TO"
                    if src and tgt and src != tgt:
                        relations_raw.append((src, rtype, tgt))
            except Exception as exc:
                logger.warning("StudyMemory extraction LLM failed, using heuristic: %s", exc)

        # 1. Upsert central studied Topic node
        nodes_added = 0
        edges_added = 0
        topic_node_id = _slug_id("topic", f"{user_id}:{main_topic}")
        source_url = f"study://{conversation_id or 'global'}/{topic_node_id}"
        try:
            await graph_store.upsert_node(
                Node(
                    node_id=topic_node_id,
                    node_type="Topic",
                    label=main_topic,
                    properties={
                        "topic": main_topic,
                        "summary": summary,
                        "content_preview": f"Q: {q_clean[:180]} | A: {a_clean[:280]}",
                        "user_id": user_id,
                        "conversation_id": conversation_id,
                        "source_type": "study_chat",
                        "source_url": source_url,
                    },
                )
            )
            nodes_added += 1
        except Exception as exc:
            logger.warning("StudyMemory upsert topic node failed: %s", exc)

        label_to_id: dict[str, str] = {main_topic.lower(): topic_node_id}
        for label, etype in entities_typed:
            ent_id = _slug_id("ent", f"{user_id}:{etype}:{label}")
            label_to_id[label.lower()] = ent_id
            try:
                await graph_store.upsert_node(
                    Node(
                        node_id=ent_id,
                        node_type=etype,
                        label=label,
                        properties={
                            "topic": main_topic,
                            "summary": summary,
                            "user_id": user_id,
                            "conversation_id": conversation_id,
                            "source_type": "study_chat",
                            "source_url": source_url,
                        },
                    )
                )
                nodes_added += 1
                await graph_store.upsert_edge(
                    Edge(
                        edge_id=_slug_id("edge", f"{ent_id}:PART_OF:{topic_node_id}"),
                        source_id=ent_id,
                        target_id=topic_node_id,
                        relation="PART_OF",
                        confidence=0.9,
                        properties={"user_id": user_id, "conversation_id": conversation_id},
                    )
                )
                edges_added += 1
            except Exception as exc:
                logger.warning("StudyMemory entity/edge upsert failed for %r: %s", label, exc)

        for src_label, rtype, tgt_label in relations_raw:
            src_id = label_to_id.get(src_label.lower())
            tgt_id = label_to_id.get(tgt_label.lower())
            if not src_id or not tgt_id:
                continue
            try:
                await graph_store.upsert_edge(
                    Edge(
                        edge_id=_slug_id("edge", f"{src_id}:{rtype}:{tgt_id}"),
                        source_id=src_id,
                        target_id=tgt_id,
                        relation=rtype,
                        confidence=0.85,
                        properties={"user_id": user_id, "conversation_id": conversation_id},
                    )
                )
                edges_added += 1
            except Exception as exc:
                logger.warning("StudyMemory relation upsert failed: %s", exc)

        # 2. Run AutoIndex Representation Program on the Q&A study turn
        rep_cfg = await load_active_representation_program(cfg.storage.sqlite_path)
        program = RepresentationProgram(rep_cfg)
        combined_text = f"Question: {q_clean}\n\nStudied Answer: {a_clean}"
        rep_chunks = program.transform_document(
            combined_text,
            title=f"Study: {main_topic}",
            topic=main_topic,
            source_type="study_chat",
            source_url=source_url,
            metadata={
                "user_id": user_id,
                "conversation_id": conversation_id,
                "node_id": topic_node_id,
            },
        )

        # 3. Index into VectorStore + BM25Store
        vector_docs: list[VectorDocument] = []
        keyword_docs: list[KeywordDocument] = []
        for ch in rep_chunks:
            doc_id = f"study_{ch.chunk_id}"
            vector_docs.append(
                VectorDocument(
                    doc_id=doc_id,
                    text=ch.represented_text,
                    metadata=ch.metadata,
                )
            )
            keyword_docs.append(
                KeywordDocument(
                    doc_id=doc_id,
                    text=ch.represented_text,
                    title=ch.title,
                    topic=ch.topic,
                    keywords=ch.keywords,
                    metadata=ch.metadata,
                )
            )

        chunks_indexed = 0
        if vector_docs:
            try:
                await vector_store.upsert(vector_docs)
                chunks_indexed = len(vector_docs)
            except Exception as exc:
                logger.warning("StudyMemory VectorStore upsert failed: %s", exc)

        if keyword_docs and keyword_store is not None:
            try:
                await keyword_store.upsert(keyword_docs)
                chunks_indexed = max(chunks_indexed, len(keyword_docs))
            except Exception as exc:
                logger.warning("StudyMemory KeywordStore upsert failed: %s", exc)

        return StudyIngestionResult(
            skipped=False,
            topic=main_topic,
            nodes_added=nodes_added,
            edges_added=edges_added,
            chunks_indexed=chunks_indexed,
            entities=[e[0] for e in entities_typed],
        )
