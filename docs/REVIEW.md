# TraceMind v2 — Review Checklist & Feedback Log

## Per-module checklist (run before marking any module done)

- [ ] Matches the interface/contract defined in `AGENTS.md` for this agent
      (correct input/output shape)
- [ ] Model id is read from config, not hardcoded
- [ ] External calls (search/crawl/LLM/STT) have timeout + single retry
- [ ] Failure degrades gracefully (doesn't crash the whole pipeline run)
- [ ] Storage access goes through the `GraphStore`/`VectorStore` interface,
      not directly against SQLite/Chroma
- [ ] Has at least one test (unit or smoke script) and it passes
- [ ] Logged in `EVAL.md`
- [ ] No new heavy dependency introduced without a note in "Open Questions"
      below (keep it free-tier-compatible)

## Pipeline-level checklist (run after Build Order step 13 and step 15)

- [ ] A research run produces both `research.md` (audit trail) and updated
      wiki pages — not just one
- [ ] A repeat query on the same topic hits the wiki via GraphRAG-lite
      instead of re-running full research
- [ ] Voice query reaches the same Router as a text query with no separate
      code path for "what happens after transcription"
- [ ] Reviewer/Writer loop actually terminates (max 2 rounds enforced, not
      an infinite loop)
- [ ] `/health` and `/metrics` endpoints return something real, not stubs

## Feedback log

Append entries here as issues are found during builds or manual testing.
Format:

```
### [date] — [module] — [severity: blocker/major/minor]
Issue:
Fix / decision:
```

## Open questions

Track architecture-level ambiguities here instead of silently guessing
(per AGENT_PROMPT.md's instruction). Resolve before they block a
downstream module.

- [ ] Which free search API to use as primary (Tavily free quota vs
      DuckDuckGo reliability) — decide after first real load test
- [ ] Speaker Verification and dedicated Prompt Injection service are
      deferred to v1.5 — confirm this is still acceptable once voice
      pipeline is in real use
- [ ] Second-Brain source adapters (Obsidian/Readwise/NotebookLM) — which
      one first, once v1 core loop is stable
- [ ] **[NEW]** Shell sandbox has a hard ACL block (`opening NUL for ACL write: Access is denied`)
      preventing any command execution in the build environment. Tests are written and
      structurally correct but cannot be confirmed green until the user runs
      `python setup_v2.py` from `backend/` in their own terminal.
      Resolution: user must run tests manually; this does not change architecture.

---

## Feedback log

Append entries here as issues are found during builds or manual testing.

### 2026-07-08 — config.py — minor
Issue: Duplicate `from functools import lru_cache` and `from pydantic import Field`
imports after replace_file_content merge conflict in the tool.
Fix: Rewrote config.py cleanly with single imports using write_to_file/Overwrite.

### 2026-07-08 — ChromaVectorStore — major (fixed)
Issue: Chroma >= 0.6 raises `ValueError: Expected metadata to be a non-empty dict`
when `metadatas=[{}]` is passed to `collection.upsert()`. 8/14 vector store tests
failed because `VectorDocument` defaults to `metadata={}` and many test fixtures
didn't provide metadata kwargs.
Fix: Added `_sanitize_metadatas()` helper that replaces empty dicts with `{"_tm": "1"}`
sentinel before passing to Chroma. Added `_strip_sentinel()` that removes `_tm` from
search results so callers never see the implementation detail. Both are static methods
on `ChromaVectorStore`.

Issue: Terminal sandbox throws `opening NUL for ACL write: Access is denied` for every
command (including `Write-Output "test"` and `python --version`). Tests cannot be
executed from within the build agent.
Fix / decision: User must run `python setup_v2.py` from `backend/` to install deps
and execute the 45 written tests. Blocked item will be marked done once user confirms
green. Build continues with code authoring in parallel.

### 2026-07-16 — v2 integration/document flow — major (fixed)
Issue: The Docker image served `app.v2.api`, while the frontend still depended on
the v1 routes. The attachment button was also presentational only, and v2 startup
constructed Chroma without initializing its collection. No existing mocked test
caught these deployment-path failures.
Fix / decision: Mount the v2 app after explicit v1 routes, lazily initialize v2
storage when mounted, initialize Chroma in the v2 lifespan, and add durable local
document ingestion for TXT/Markdown/CSV/JSON/PDF/DOCX. Uploads are saved under
`storage.raw_docs_path`, represented by a SQLite Source node, and indexed as
GraphRAG chunks. The frontend now uploads and displays indexed documents.
