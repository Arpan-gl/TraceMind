# TraceMind v2 — Agent Roster

Each agent below is a discrete, testable unit. Build and review them in this
order (matches `AGENT_PROMPT.md` §Build Order). "Model" = OpenRouter model
tier, not a hardcoded id — read from config.

---

### 1. Intent Router (text + voice entry point)
- **Input**: raw user text (already transcribed if voice)
- **Output**: `{route: "chat" | "deep_research" | "wiki_query", confidence}`
- **Model**: small/cheap tier (fast, low-cost — this runs on every message)
- **Notes**: also fires for voice Intent Classifier step — same agent, two callers

### 2. Clarification Agent
- **Input**: research topic
- **Output**: clarifying question, OR pass-through if unambiguous
- **Model**: cheap tier
- **Only fires when**: topic is under ~4 words with no clear scope, or
  planner flags low confidence in Stage 3

### 3. Research Planner
- **Input**: clarified topic / research brief
- **Output**: sub-questions list, which SourceAdapters to invoke, round count (default 2-3)
- **Model**: default tier
- **Tools**: none directly — produces a plan consumed by the Orchestrator

### 4. Source Agents (subagents, run in parallel via asyncio.gather)
- **Web Agent** — Tavily/DuckDuckGo search + crawl_url
- **GitHub Agent** — GitHub REST API search + repo readme ingest
- **Paper Agent** — arXiv API search
- **Second-Brain Agent** *(v2 extension)* — local Obsidian/notes search, same interface as Web Agent
- **Input**: one sub-question
- **Output**: ranked list of candidate sources with snippet + url + metadata
- **Model**: cheap tier for query generation, no model needed for the fetch itself

### 5. Ranker
- **Input**: all candidate sources across all sub-questions
- **Output**: ordered list with relevance/recency/source-type score, split into top-k / rest
- **Model**: cheap tier (batched scoring, not one call per source)

### 6. Compressor
- **Input**: rest-of-list sources (not fully scraped)
- **Output**: 2-4 sentence summary per source
- **Model**: cheap tier

### 7. Processing Pipeline Agent (Stage D, §3.4 of ARCHITECTURE.md)
- **Input**: raw scraped documents + summaries
- **Output**: cleaned chunks → claims → entities → dedup'd → evidence-scored → contradictions flagged
- **Model**: default tier for claim/entity extraction, cheap tier for cleaning/chunking (non-LLM where possible — use regex/heuristics for cleaning)

### 8. Graph Builder
- **Input**: claims + entities + sources
- **Output**: writes/updates SQLite graph tables per schema in ARCHITECTURE.md §6
- **Model**: none — deterministic write, no LLM call

### 9. Wiki Generator (Orchestrator-Worker)
- **Input**: graph nodes needing a page (new or stale)
- **Output**: draft wiki pages (entity / concept / comparison / question types)
- **Model**: default tier

### 10. Reviewer (Evaluator half of Evaluator-Optimizer loop)
- **Input**: draft wiki page
- **Output**: pass/fail + specific revision notes (citation missing, contradiction unresolved, stale source, etc.)
- **Model**: default tier
- **Max 2 revision rounds** with Writer before accepting best-effort

### 11. Writer (Optimizer half)
- **Input**: draft page + Reviewer notes
- **Output**: revised page
- **Model**: default tier

### 12. Report Service
- **Input**: full wiki set for a research run
- **Output**: single Markdown report (optional PDF export via the pdf skill downstream)
- **Model**: default tier for the executive summary only; body is assembled from wiki pages, not regenerated

### 13. GraphRAG-lite Chat Agent
- **Input**: user question during normal chat
- **Output**: answer grounded in existing wiki pages if a confident match exists; otherwise triggers Deep Research
- **Model**: default tier
- **Retrieval**: Chroma vector search + SQLite graph traversal (1-hop from matched entity)

### 14. Conversation Memory
- **Input/Output**: session-scoped message history
- **Model**: none — plain storage, summarized by a cheap-tier call only once history exceeds context budget

---

## Model tier guidance

Don't hardcode model ids. `config.yaml` should define:
```yaml
llm:
  default_model: <best general-purpose model available on OpenRouter at build time>
  cheap_model: <fast/cheap model for high-volume calls>
stt:
  provider: groq
  model: <current Groq-hosted whisper model>
```
