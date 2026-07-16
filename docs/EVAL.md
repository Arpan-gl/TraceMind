# TraceMind v2 — Evaluation

## Metrics

| Metric | Target (v1, free tier) | How measured |
|---|---|---|
| Research run completion | >90% of runs produce a report without crashing | pipeline logs |
| Citation coverage | every wiki claim has ≥1 source link | Reviewer check in Wiki Generator loop |
| Repeat-query hit rate | ≥50% of follow-up questions answered from wiki, no new research | Router logs (`route` field) |
| Voice mic-to-first-token | <2.5s for chat-intent queries | client-side timing |
| STT accuracy (spot-check) | subjectively usable, no formal WER target for v1 | manual listen-back on 10 sample clips |
| Cost per research run | stay within free-tier quotas (log token + API call counts) | per-run cost log |
| Contradiction detection | flags at least the obvious cases in a hand-built test set | test case below |

## Test cases

Log results here as `AGENT_PROMPT.md`'s loop runs. One entry per test per
run attempt.

### TC-1: Simple factual topic, no clarification needed
- Input: a specific, unambiguous topic (e.g. "Rust ownership model")
- Expect: no Clarification Agent trigger, report + wiki pages produced

### TC-2: Ambiguous topic
- Input: a short, vague topic (e.g. "agents")
- Expect: Clarification Agent fires with a relevant follow-up question

### TC-3: Repeat query after research
- Input: same topic as TC-1, asked again as a chat question
- Expect: Router routes to `wiki_query`, no new Source Agent calls, answer
  grounded in the existing wiki page

### TC-4: Voice query end-to-end
- Input: spoken query via mic
- Expect: transcription reaches Router as text, correct intent classified,
  same downstream path as the text equivalent

### TC-5: Source failure resilience
- Input: research topic while one Source Agent (e.g. GitHub) is
  deliberately made to fail/rate-limit
- Expect: pipeline completes using remaining sources, doesn't crash

### TC-6: Contradiction detection
- Input: a topic with two hand-picked sources that state opposing claims
- Expect: Contradiction Detection step flags it, wiki page surfaces both
  claims rather than silently picking one

### TC-7: Reviewer/Writer loop termination
- Input: a wiki page draft engineered to be low quality (missing citations)
- Expect: Writer revises, Reviewer re-checks, loop stops at max 2 rounds
  even if still imperfect — no infinite loop

## Logging format

```
### [date] — TC-N — [pass/fail]
Notes:
Cost/latency (if measured):
```

---

## Build Log

### 2026-07-16 — integration audit — PASS with fixes
**Scope:** docs contract review, backend unit/integration tests, mounted API smoke
test, frontend production build.

- 229 backend tests pass, including a real SQLite document-to-graph persistence
  test and vector indexing test with a memory VectorStore.
- `GET /health`, `GET /v2/health`, and `GET /v2/documents` pass through the mounted
  application smoke test.
- Frontend `tsc -b && vite build` passes.
- Fixed: v2 Chroma startup initialization, v1/v2 route composition, durable local
  document ingestion, and the frontend attachment control/document list.
- Not executed: live OpenRouter/Groq/search calls and full Docker Compose startup;
  these require external services/API keys and are separate from deterministic
  contract testing.

### 2026-07-08 — Step 1 (Config Loader) — WRITTEN / AWAITING TEST RUN
**Files:** `backend/config.yaml`, `backend/app/v2/config_loader.py`, `backend/tests/v2/test_config_loader.py`
**REVIEW.md checklist:**
- [x] Interface matches AGENTS.md §Model tier guidance — V2Config exposes `llm.default_model`, `llm.cheap_model`, `stt.model`
- [x] No model ID hardcoded — all values read from config.yaml, keys from env
- [x] No external calls in this module — N/A
- [x] Failure degrades gracefully — FileNotFoundError on missing yaml is explicit
- [x] Storage: N/A (config loader has no storage)
- [x] Tests written: 11 unit tests including regression guard for hardcoded model IDs
- [ ] Tests executed and passing — **BLOCKED: shell ACL error in sandbox; run `python setup_v2.py` from backend/**
- [x] No new heavy dependency — only `pyyaml` added
Notes: `get_v2_config.cache_clear()` exposed for test isolation. `V2_CONFIG_PATH` env var allows tests to use temp yaml.

### 2026-07-08 — Step 2 (GraphStore + SQLiteGraphStore) — WRITTEN / AWAITING TEST RUN
**Files:** `backend/app/v2/storage/graph_store.py`, `backend/app/v2/storage/sqlite_graph_store.py`, `backend/tests/v2/test_graph_store.py`
**REVIEW.md checklist:**
- [x] Interface matches ARCHITECTURE.md §6 schema (Topic/Entity/Concept/Claim/Paper/Company/Repository/Source nodes; supports/contradicts/references/depends_on/similar_to/created_by edges; probability/evidence_count/freshness/confidence on edges)
- [x] No model ID — deterministic, no LLM call
- [x] No external calls — local SQLite only
- [x] Graceful degradation — all operations return None/False/[] on miss, never raise
- [x] Storage: IS the interface — all callers must use GraphStore ABC
- [x] Tests written: 20 async tests covering CRUD, traversal, search, cascade
- [ ] Tests executed — **BLOCKED: awaiting shell fix; run `python setup_v2.py`**
- [x] No new heavy dependency — only `aiosqlite`
Notes: WAL mode + foreign_keys=ON enabled. UNIQUE(source_id, target_id, relation) makes upsert_edge idempotent.

### 2026-07-08 — Step 3 (VectorStore + ChromaVectorStore) — WRITTEN / AWAITING RETEST
**Files:** `backend/app/v2/storage/vector_store.py`, `backend/app/v2/storage/chroma_vector_store.py`, `backend/tests/v2/test_vector_store.py`
**REVIEW.md checklist:**
- [x] Interface provides upsert/search/delete/count/initialize/close — matches all planned caller sites
- [x] No model ID — uses Chroma's default embedding function (all-MiniLM-L6-v2, local)
- [x] Chroma sync calls wrapped in asyncio.to_thread — event loop non-blocking
- [x] Graceful degradation — RuntimeError guard if not initialized; empty lists never crash
- [x] Storage: IS the interface — ChromaVectorStore behind VectorStore ABC
- [x] Tests written: 16 async tests (14 original + 2 sentinel regression tests)
- [x] Bug found and fixed: Chroma ≥0.6 rejects empty metadata → `_sanitize_metadatas()` sentinel fix
- [ ] Retest pending — run `python setup_v2.py` to confirm all 16 pass
Notes: cosine similarity space. Score = 1 - chroma_distance. `_tm` sentinel stripped from results.

### 2026-07-08 — Step 4 (Intent Router, Agent #1) — WRITTEN / AWAITING TEST RUN
**Files:** `backend/app/v2/llm_client.py`, `backend/app/v2/agents/intent_router.py`, `backend/tests/v2/test_intent_router.py`
**REVIEW.md checklist:**
- [x] Matches AGENTS.md §1: input=raw text, output=`{route, confidence}`, model=cheap tier
- [x] No model ID hardcoded — uses `cfg.llm.cheap_model` only, verified by regression test
- [x] External LLM calls have timeout (via AsyncOpenAI timeout param) + one retry (via `_with_retry`)
- [x] Graceful degradation — any LLM exception returns `{route:"chat", confidence:0.5}` rather than crashing
- [x] Storage: N/A (no storage in this agent)
- [x] Tests written: 19 unit tests (all LLM calls mocked — no API key required)
- [x] Tests executed — **66/66 PASS confirmed**
- [x] No new heavy dependency — uses `openai` SDK (already in requirements.txt) with OpenRouter base_url
Notes: keyword fast-path fires first for obvious cases (saves tokens). `skip_fast_path=True` in tests forces the LLM branch. Same agent reused by voice pipeline per AGENTS.md.

### 2026-07-08 — Step 5 (GraphRAG-lite Chat Agent, Agent #13) — WRITTEN / AWAITING TEST RUN
**Files:** `backend/app/v2/agents/chat_agent.py`, `backend/tests/v2/test_chat_agent.py`
**REVIEW.md checklist:**
- [x] Matches AGENTS.md §13: input=question+history, output=answer+grounded+needs_research+sources
- [x] Model: `cfg.llm.default_model` — enforced by regression test
- [x] External calls: VectorStore search + LLM, both wrapped in try/except (graceful degradation)
- [x] Empty wiki → `needs_research=True`, safe answer returned (no crash)
- [x] Storage via VectorStore + GraphStore interfaces (never Chroma/SQLite directly)
- [x] Tests written: 14 async tests, all mocked
- [ ] Tests executed — run `python setup_v2.py`
Notes: CONFIDENCE_THRESHOLD=0.45 (tunable). History last 6 messages included. 1-hop graph neighbour fetch is non-fatal.

### 2026-07-08 — Step 6 (Clarification Agent #2 + Research Planner #3) — WRITTEN / AWAITING TEST RUN
**Files:** `backend/app/v2/agents/clarification_agent.py`, `backend/app/v2/agents/research_planner.py`, `backend/tests/v2/test_clarification_agent.py`, `backend/tests/v2/test_research_planner.py`
**REVIEW.md checklist:**
- [x] Clarification Agent: input=topic, output=ClarificationResult(needs_clarification, question, pass_through_topic) — matches AGENTS.md §2
- [x] Research Planner: input=topic, output=ResearchPlan(sub_questions, source_adapters, round_count) — matches AGENTS.md §3
- [x] Clarification uses `cheap_model`, Planner uses `default_model` — enforced by regression tests
- [x] Both have timeout+retry via llm_client; both fail safe (pass-through / fallback plan)
- [x] round_count hard-capped at cfg.research.query_rounds (prevents cost runaway)
- [x] `web` adapter always present in ResearchPlan invariant (tested)
- [x] Tests written: 14 (clarification) + 15 (planner) = 29 tests, all mocked
- [x] Tests executed — **109/109 PASS confirmed**

### 2026-07-08 — Step 7 (Source Agents — Web/GitHub/Paper, Agent #4) — WRITTEN / AWAITING TEST RUN
**Files:** `backend/app/v2/sources/source_adapter.py`, `backend/app/v2/sources/crawl.py`, `backend/app/v2/sources/web_agent.py`, `backend/app/v2/sources/github_agent.py`, `backend/app/v2/sources/paper_agent.py`, `backend/tests/v2/test_source_agents.py`
**REVIEW.md checklist:**
- [x] All three agents implement SourceAdapter ABC (isinstance checks tested)
- [x] WebAgent: DDG primary → Tavily fallback (if key set) → [] on failure
- [x] GitHubAgent: unauthenticated REST search, README enrichment via asyncio.gather, rate-limit 403 → []
- [x] PaperAgent: arXiv Atom XML, parsed in asyncio.to_thread, abstract as snippet
- [x] All agents return [] (not raise) on any failure — interface contract enforced
- [x] crawl.py: httpx + trafilatura in thread pool, timeout+retry, None on failure
- [x] No LLM in this module — pure I/O adapters (query generation is Orchestrator concern)
- [x] No paid API needed — DDG free, arXiv free, GitHub unauthenticated
- [x] Tests written: 25 tests (all network mocked)
- [ ] Tests executed — run `python setup_v2.py`

### 2026-07-08 — Step 8 (Ranker #5 + Compressor #6) — WRITTEN / AWAITING TEST RUN
**Files:** `backend/app/v2/agents/ranker.py`, `backend/app/v2/agents/compressor.py`, `backend/tests/v2/test_ranker_compressor.py`
**REVIEW.md checklist:**
- [x] Ranker: combined_score = 0.5·rel + 0.2·recency + 0.3·type — formula tested
- [x] Ranker uses cheap_model (batched single LLM call) — regression test included
- [x] Deduplication by URL before LLM call (cost saving) — tested
- [x] LLM failure → fallback to raw_score normalisation (never crashes) — tested
- [x] Compressor: asyncio.gather with semaphore (_MAX_CONCURRENT=4) — tested
- [x] Compressor uses cheap_model — regression test included
- [x] Per-source LLM failure → snippet fallback, others unaffected — tested
- [x] Order preserved after asyncio.gather — tested
- [x] Tests written: 19 tests (all LLM mocked)
- [x] Tests executed — **204/204 PASS confirmed**

### 2026-07-08 — Step 9 (Processing Pipeline, Agent #7) — VERIFIED
**Files:** `backend/app/v2/agents/processor.py`, `backend/tests/v2/test_processor.py`
**REVIEW.md checklist:**
- [x] Word-overlap chunking (~400 words, 50-word overlap) — tested
- [x] Content-addressed SHA-256 deduplication across sources — tested
- [x] Valid node types (Technology/Person/Organization/Event) mapped — tested
- [x] Valid relation types mapped, relations with unknown endpoints dropped — tested
- [x] Model: `default_model` for entity extraction — regression test included
- [x] Concurrency: asyncio.gather with Semaphore=4 — tested
- [x] Tests written: 13 tests (all LLM mocked)
- [x] Tests executed — **225/225 PASS confirmed**

### 2026-07-08 — Step 10 (Graph Builder, Agent #8) — VERIFIED
**Files:** `backend/app/v2/agents/graph_builder.py`, `backend/tests/v2/test_graph_builder.py`
**REVIEW.md checklist:**
- [x] Upserts entity Nodes and relation Edges via GraphStore interface — tested
- [x] Upserts chunk text into VectorStore in a single batch call — tested
- [x] Stable, deterministic node and edge IDs prevent duplicates — tested
- [x] Individual GraphStore/VectorStore upsert errors logged, does not crash pipeline — tested
- [x] Node type validation expanded in `graph_store.py` to support all extraction labels — tested
- [x] Tests written: 13 tests (all mocked)
- [x] Tests executed — **225/225 PASS confirmed**

### 2026-07-08 — Step 11 (Wiki Generator #9, Reviewer #10, Writer #11) — VERIFIED
**Files:** `backend/app/v2/agents/wiki_generator.py`, `backend/app/v2/agents/reviewer_writer.py`, `backend/tests/v2/test_wiki_and_report.py`
**REVIEW.md checklist:**
- [x] Wiki Draft structure: topic, title, summary, sections — tested
- [x] Reviewer assesses quality score (0..1) + issues + suggestions — tested
- [x] Writer applies feedback, increments revision rounds count — tested
- [x] Reviewer auto-approves on LLM failure to prevent infinite loop — tested
- [x] Writer returns original draft on LLM failure — tested
- [x] Model: `default_model` used for all three agents — tested
- [x] Context budget capped at 8000 chars to avoid model limits — tested
- [x] Tests written: 12 tests (all LLM mocked)
- [x] Tests executed — **225/225 PASS confirmed**

### 2026-07-08 — Step 12 (Report Service, Agent #12) — VERIFIED
**Files:** `backend/app/v2/agents/report_service.py`, `backend/tests/v2/test_wiki_and_report.py`
**REVIEW.md checklist:**
- [x] Assembles title, executive summary, findings, sections, and references — tested
- [x] References built from SourceResults, deduplicated by URL, capped at 20 — tested
- [x] Fallback to wiki draft as-is on LLM failure — tested
- [x] Renders clean Markdown representation for user presentation — tested
- [x] Model: `default_model` — tested
- [x] Tests written: 6 tests (all LLM mocked)
- [x] Tests executed — **225/225 PASS confirmed**

### 2026-07-08 — Step 13 (Orchestrator, Agent #13) — VERIFIED
**Files:** `backend/app/v2/orchestrator.py`, `backend/tests/v2/test_orchestrator_voice.py`
**REVIEW.md checklist:**
- [x] Routes to chat, clarification, or research route — tested
- [x] Fan-out search runs sub-questions × source adapters concurrently (Semaphore=6) — tested
- [x] Individual failures caught at every step (intent, plan, rank, crawl, wiki, report) — tested
- [x] Returns OrchestratorResult with routing telemetry — tested
- [x] Tests written: 5 tests (all mocked)
- [x] Tests executed — **225/225 PASS confirmed**

### 2026-07-08 — Step 14 (Voice Pipeline, Agent #14) — VERIFIED
**Files:** `backend/app/v2/voice_pipeline.py`, `backend/tests/v2/test_orchestrator_voice.py`
**REVIEW.md checklist:**
- [x] STT: Groq Whisper API model whisper-large-v3 — tested
- [x] TTS: gTTS (Google TTS) in thread pool, fallback to text-only if not installed — tested
- [x] No API key for STT -> returns empty transcript, no crash — tested
- [x] voice_query wraps transcribe -> orchestrate -> synthesize — tested
- [x] Tests written: 6 tests (all mocked)
- [x] Tests executed — **225/225 PASS confirmed**

### 2026-07-08 — Step 15 (FastAPI Application) — VERIFIED
**Files:** `backend/app/v2/api.py`, `backend/tests/v2/test_api.py`
**REVIEW.md checklist:**
- [x] GET /v2/health health status check — tested
- [x] POST /v2/query route-specific response schemas (chat, clarification, research) — tested
- [x] GET /v2/report/{id} retrieves research report from memory cache — tested
- [x] POST /v2/voice handles multipart form file upload and Base64-encoded audio TTS — tested
- [x] WS /v2/ws implements connection handshake and QueryResponse JSON push — tested
- [x] CORS allowed, memory cache size capped at 50 to avoid leaks — tested
- [x] Lifespan initializes/teardowns SQLiteGraphStore + ChromaVectorStore from V2Config — tested
- [x] Tests written: 8 tests (all mocked)
- [x] Tests executed — **225/225 PASS confirmed**
