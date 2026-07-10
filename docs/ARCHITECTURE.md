# TraceMind v2 — Architecture (Free-Tier Edition)

## 0. Ground truth precedence

This file is the source of truth for structure. Where it conflicts with
`TraceMind_Deep_Research_System_Design_v1.pdf` or the `_6_Pages.pdf`, **this
file wins** — those PDFs describe the eventual production shape (Neo4j,
Kafka, Temporal, Qdrant). This file describes the same shape rebuilt on
free/cheap infrastructure so it can actually ship as a solo project, with a
clean upgrade seam to the production stack later (see `ROADMAP.md`).

## 1. Vision

One system, two front doors (text chat, voice), one shared brain. A query
either gets a direct chat answer, or triggers the Deep Research loop, whose
output is not a static file but a growing **wiki layer** (entities, concepts,
comparisons, questions) that later chat turns query instead of re-researching.

## 2. Top-level request flow

```
                         ┌──────────────┐
   text query ──────────▶│              │
                         │   Router     │
   voice query ─────────▶│  (intent)    │
                         └──────┬───────┘
                                │
                 ┌──────────────┴───────────────┐
                 ▼                               ▼
          Normal Chat                     Deep Research Loop
      (GraphRAG-lite retrieval           (Clarify → Plan → Fan-out
       over existing wiki first,          → Rank → Compress → Wiki)
       else fresh research)
                 │                               │
                 └───────────────┬───────────────┘
                                 ▼
                          Streaming Response
```

Voice queries pass through the Voice Pipeline (§4) first; its output is
plain text that enters the Router exactly like a typed query — the two
front doors converge before hitting research/chat logic. This is the same
separation the TraceMind PDF makes (chatbot infra untouched, Deep Research
is a new orchestration layer in front of it).

## 3. Deep Research Pipeline

Synthesized from the Nova/Brown MCP diagram + the v1/v2 loop slides + the
wiki-layer slide. Three stages: **Nova** (research MCP server), **the loop**
(fan-out/rank/compress), **Brown** (wiki/report writing loop).

### 3.1 Stage A — Clarify & Plan

```
User Topic → Clarification Agent (only fires if query is ambiguous)
           → Research Brief (what "done" looks like, sub-questions)
           → Research Planner (decides which source agents to invoke)
```

### 3.2 Stage B — Nova: the research MCP server

Exposes these tools to the Planner/Orchestrator (mirrors the Nova diagram):

| Tool            | Free-tier implementation                              |
|-----------------|----------------------------------------------------------|
| generate_query  | OpenRouter LLM call, produces N query variants            |
| call_search     | Tavily free tier / DuckDuckGo HTML search (no paid SerpAPI yet) |
| crawl_url       | `httpx` + `readability`/`trafilatura` extraction           |
| ingest_github   | GitHub REST API (unauthenticated rate limit is enough at low volume) |
| transcribe_youtube | `youtube-transcript-api` (free, no Whisper needed for captions) |

Resources: `recent_inputs` (last N research runs, for dedup), `config`
(source weights, model choice).

### 3.3 Stage C — Fan-out, rank, scrape (the loop)

This is the v1/v2 slide made concrete:

```
Topic (+ optional golden links)
   │
   ▼
Seed context (scrape golden links if given)
   │
   ▼
Query rounds (×2–3)              ─┐
   Main agent fans out to:        │  each subagent = one generate_query
   subagent Q1..Q6                │  + call_search, run in parallel
   (Web | GitHub | Papers | ...)  │  via asyncio.gather, not Kafka
   ─────────────────────────────┘
   │
   ▼
Rank sources (LLM relevance + recency + source-type weight score)
   │
   ├─▶ top-k  → fully scraped (crawl_url)
   └─▶ rest   → summarized only (cheaper, fewer tokens)
   │
   ▼
research.md  (the "static pile" — kept as raw audit trail, not the product)
```

v2 extension (from the "aim the loop at my Second Brain" slide): the same
fan-out can target personal sources (Obsidian vault, GitHub repos, saved
notes) instead of/in addition to the public web — same Planner, different
`call_search` implementation swapped for a local file-search tool. Build
this as a second `SourceAdapter`, not a fork of the pipeline.

### 3.4 Stage D — Processing pipeline (normalize before building knowledge)

Straight from the TraceMind PDF page 3, unchanged in shape, cheap in
implementation:

```
Raw Documents → Cleaning → Chunking → Metadata Extraction
             → Claim Extraction → Entity Extraction
             → Deduplication → Evidence Scoring
             → Contradiction Detection
```

All steps are single LLM calls or regex/heuristics — no dedicated
extraction microservices at this scale.

### 3.5 Stage E — Brown: the wiki/report writing loop

From the Nova/Brown diagram's Orchestrator-Worker → Evaluator-Optimizer
pattern, and the wiki-layer slide's four node types:

```
Claims + Entities + Sources
   │
   ▼
Wiki Generator (Orchestrator-Worker)
   creates/updates pages for: entity | concept | comparison | question
   each page links to its supporting claims + source citations
   │
   ▼
Evaluator-Optimizer loop (Reviewer ↔ Writer)
   Reviewer checks: citation present? contradiction flagged? stale?
   Writer revises until Reviewer passes or max 2 revision rounds
   │
   ▼
Report Service → Markdown (+ optional PDF export via existing pdf skill)
```

This replaces the "static pile" from the v1 slide with the wiki layer from
the wiki slide — `research.md` becomes an intermediate artifact, not the
final product.

## 4. Voice Pipeline

Adapted from the uploaded voice flowchart. Full chain shown; v1-scope items
marked **[v1]**, later items marked **[v1.5+]**.

```
User Speech
   │
   ▼
Microphone                                  [v1]
   │
   ▼
AudioWorklet / WebRTC (browser capture, chunked PCM)   [v1]
   │
   ▼
Voice Activity Detection (webrtcvad or Silero VAD)     [v1]
   │
   ▼
Speaker Verification                                    [v1.5 — skip for v1]
   │
   ▼
Noise Reduction (RNNoise or skip if VAD is clean enough) [v1, best-effort]
   │
   ▼
Streaming STT — Groq API, whisper-large-v3               [v1]
   │
   ▼
Prompt Injection Detector                                [v1: inline regex/
   │                                                       heuristic check,
   │                                                       not a separate
   │                                                       service — see
   │                                                       ROADMAP.md]
   ▼
Intent Classifier (route: chat vs deep-research vs        [v1]
   command — single small LLM call or keyword+LLM hybrid)
   │
   ▼
Conversation Memory (session-scoped, SQLite or in-memory) [v1]
   │
   ▼
LLM (OpenRouter)  ──▶ enters Router at §2 exactly like a typed query
```

Latency budget for v1 (target, not guaranteed): mic-to-first-token under
~2.5s for chat-intent queries. Deep-research-intent queries should
immediately acknowledge ("researching this now...") rather than block.

## 5. Storage (free-tier substitutions for the PDF's production stack)

| PDF (production)      | v2 free-tier                                   | Upgrade seam                     |
|------------------------|--------------------------------------------------|-----------------------------------|
| Neo4j/Memgraph         | SQLite tables (`nodes`, `edges`) + JSON blobs     | swap DAO layer, keep schema (§6) |
| Qdrant/Weaviate        | Chroma (local, embedded)                          | same client interface as Qdrant  |
| RabbitMQ/Kafka         | `asyncio.Queue` / FastAPI `BackgroundTasks`       | swap for Celery+Redis first, then Kafka |
| Temporal/LangGraph     | plain Python orchestrator class with retry logic  | LangGraph is a drop-in later     |
| PostgreSQL metadata    | SQLite                                            | swap connection string           |
| Object storage         | local filesystem (`/data/raw/`)                   | swap for S3-compatible (R2/MinIO)|
| Prometheus/Grafana     | structured JSON logging + simple `/health` + `/metrics` endpoint | swap for real Prometheus exporter |

Keep every DAO/client behind an interface (`GraphStore`, `VectorStore`,
`TaskQueue`) so the swap is a config change, not a rewrite — this is the
whole point of building it this way now.

## 6. Graph schema (unchanged from PDF, just stored cheaper)

Nodes: `Topic, Entity, Concept, Claim, Paper, Company, Repository, Source`
Edges: `supports, contradicts, references, depends_on, similar_to, created_by`
Each edge stores: `probability, evidence_count, freshness, confidence`.

## 7. LLM & model routing

- All chat/agent LLM calls go through **OpenRouter**, one client, model
  configurable via `config.yaml`.
- Default model: pick one strong general-purpose model as default (e.g. a
  current top OpenRouter-listed model at build time — do not hardcode a
  specific model id in code; read from config so it can be swapped without
  a deploy).
- Fallback model: a second, cheaper model for high-volume calls (query
  generation, ranking) where the default model's cost/latency isn't
  justified.
- STT: Groq, `whisper-large-v3` (or current best Groq-hosted STT model —
  check Groq's model list at integration time, don't hardcode).

## 8. API surface (v1)

```
POST /chat                — text query, streams response
POST /voice/stream         — WebSocket, streams audio in / text+audio out
POST /research              — kicks off deep research run, returns run_id
GET  /research/{run_id}     — status/result
GET  /wiki/{entity}         — wiki page for an entity/concept
GET  /wiki/search?q=        — search existing wiki before re-researching
GET  /health
GET  /metrics
```

## 9. Tech stack summary

- Backend: FastAPI (async), Python 3.11+
- LLM: OpenRouter (chat + agents), Groq (STT)
- Storage: SQLite (metadata + graph), Chroma (vectors), local filesystem (raw docs)
- Search: Tavily (free tier) + DuckDuckGo fallback + GitHub API + arXiv API + `youtube-transcript-api`
- Frontend: Next.js (reuse ResearchForge/PaperMind patterns where applicable)
- Task execution: asyncio, no external queue for v1

## 10. Explicit non-goals for v1

- No payments/billing (see `ROADMAP.md`)
- No speaker verification
- No dedicated prompt-injection microservice
- No Kafka/Temporal/Neo4j — the interfaces exist, the heavy backends don't
