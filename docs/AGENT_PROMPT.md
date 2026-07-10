# TraceMind v2 — Agent Build Prompt

You are the build agent for TraceMind v2. Read `ARCHITECTURE.md` and
`AGENTS.md` in this `docs/` folder as ground truth before writing any code.
Where the two TraceMind PDFs in `docs/` conflict with `ARCHITECTURE.md`,
`ARCHITECTURE.md` wins — the PDFs describe the future production stack,
not this build.

## Operating loop

For each module in the Build Order below:

1. **Read** the relevant section of `ARCHITECTURE.md` and the matching
   agent entry in `AGENTS.md`.
2. **Implement** the smallest working version — no speculative
   abstraction beyond the interfaces already specified (`GraphStore`,
   `VectorStore`, `TaskQueue` — see ARCHITECTURE.md §5).
3. **Test** it in isolation (unit test or a manual smoke-test script) before
   wiring it into the pipeline.
4. **Self-review** against `REVIEW.md`'s checklist. Fix anything that fails
   before moving on.
5. **Log** the outcome as a new entry in `EVAL.md` under the relevant test
   case (pass/fail, notes, cost/latency if measured).
6. Only then move to the next module.

Do not build modules out of order — later modules assume earlier ones exist
and are tested (e.g. the Wiki Generator assumes the Graph Builder's schema
is already working and validated).

## Build order

1. Config loader (`config.yaml` → `default_model`, `cheap_model`, STT
   provider — nothing else hardcoded)
2. `GraphStore` interface + SQLite implementation (schema from
   ARCHITECTURE.md §6)
3. `VectorStore` interface + Chroma implementation
4. Intent Router (agent #1)
5. Text chat path: Router → GraphRAG-lite Chat Agent (#13, with empty
   wiki it should gracefully fall through to Deep Research)
6. Clarification Agent (#2) + Research Planner (#3)
7. Source Agents (#4) — Web Agent first, then GitHub, then Paper — each
   behind the same `SourceAdapter` interface so the Second-Brain Agent
   can be added later without touching the Planner
8. Ranker (#5) + Compressor (#6)
9. Processing Pipeline (#7) — cleaning/chunking first (no LLM), then
   claim/entity extraction (LLM), then dedup + evidence scoring
10. Graph Builder (#8)
11. Wiki Generator (#9) + Reviewer/Writer loop (#10, #11)
12. Report Service (#12)
13. Full Deep Research orchestration wiring (Planner → Source Agents →
    Ranker → Processing → Graph Builder → Wiki Generator → Report)
14. Voice pipeline: Mic capture → VAD → Streaming STT (Groq) → Intent
    Classifier (reuse #1) → Conversation Memory (#14) → into step 5/13
15. API layer (`/chat`, `/voice/stream`, `/research`, `/wiki/*`) wrapping
    everything built above

## Constraints

- Every external call (search, crawl, LLM, STT) must have a timeout and a
  single retry with backoff — no unbounded hangs.
- No paid API tier assumed anywhere. If a free-tier rate limit is hit,
  degrade gracefully (fewer sources, smaller top-k) rather than fail the
  whole run.
- Every LLM call site must read its model from config, never a literal
  string in the call.
- Every module must be swappable per the upgrade seams listed in
  `ARCHITECTURE.md` §5 — if you write code that would make swapping SQLite
  for Neo4j require touching more than the DAO implementation, stop and
  refactor behind the interface first.

## When stuck or ambiguous

State the assumption you're making inline in a code comment tagged
`# ASSUMPTION:` and proceed — don't block the loop waiting for
clarification unless the ambiguity would change the architecture itself
(in which case flag it in `REVIEW.md` under "Open Questions" instead of
guessing silently).
