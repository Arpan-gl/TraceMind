"""
TraceMind v2 — Bootstrap and test runner script.
Run this from the backend/ directory:

    python setup_v2.py

It will:
1. Install all v2-required pip packages (tries --user if direct install fails).
2. Run pytest for the three Step 1-3 test modules.
3. Print a pass/fail summary.
"""

import subprocess
import sys
import importlib
import os
from pathlib import Path

HERE = Path(__file__).parent  # backend/

# Packages needed for Steps 1-3 tests
REQUIRED_PACKAGES = [
    ("yaml",                    "pyyaml>=6.0"),
    ("aiosqlite",               "aiosqlite>=0.20.0"),
    ("chromadb",                "chromadb==0.5.3"),
    ("pytest_asyncio",          "pytest-asyncio>=0.23.0"),
    ("anyio",                   "anyio>=4.0"),
    ("openai",                  "openai>=1.30.0"),
    # Pre-install for later modules — non-critical for current tests
    ("httpx",                   "httpx>=0.27.0"),
    ("trafilatura",             "trafilatura>=1.9.0"),
    ("duckduckgo_search",       "duckduckgo-search>=6.0.0"),
    ("youtube_transcript_api",  "youtube-transcript-api>=0.6.0"),
]

# Only these are required to run the current tests — others are best-effort
CRITICAL = {"yaml", "aiosqlite", "chromadb", "pytest_asyncio", "anyio", "openai"}

TEST_MODULES = [
    "tests/v2/test_config_loader.py",
    "tests/v2/test_graph_store.py",
    "tests/v2/test_vector_store.py",
    "tests/v2/test_intent_router.py",
    "tests/v2/test_chat_agent.py",
    "tests/v2/test_clarification_agent.py",
    "tests/v2/test_research_planner.py",
    "tests/v2/test_source_agents.py",
    "tests/v2/test_ranker_compressor.py",
    "tests/v2/test_processor.py",
    "tests/v2/test_graph_builder.py",
    "tests/v2/test_wiki_and_report.py",
    "tests/v2/test_orchestrator_voice.py",
    "tests/v2/test_api.py",
]


def is_installed(import_name: str) -> bool:
    try:
        importlib.import_module(import_name)
        return True
    except ImportError:
        return False


def try_install(pkg_spec: str, *, user: bool = False) -> bool:
    cmd = [sys.executable, "-m", "pip", "install"]
    if user:
        cmd.append("--user")
    cmd.append(pkg_spec)
    print(f"    pip install {'--user ' if user else ''}{pkg_spec} ...", end=" ", flush=True)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        print("✓")
        return True
    else:
        print(f"✗  ({result.stderr.strip().splitlines()[-1] if result.stderr.strip() else 'unknown error'})")
        return False


def main():
    python = sys.executable
    print(f"Python: {python}")
    print("=" * 60)

    # -----------------------------------------------------------------------
    # Step 1: Install packages
    # -----------------------------------------------------------------------
    print("\n[1/2] Installing v2 dependencies (one at a time, --user fallback)...")
    missing_critical = []

    for import_name, pkg_spec in REQUIRED_PACKAGES:
        if is_installed(import_name):
            print(f"    {pkg_spec:40s} already installed ✓")
            continue
        # Try direct install first; if it fails (e.g. locked file), try --user
        ok = try_install(pkg_spec)
        if not ok:
            ok = try_install(pkg_spec, user=True)
        if not ok and import_name in CRITICAL:
            missing_critical.append(pkg_spec)

    if missing_critical:
        print(f"\n✗ Critical packages failed to install: {missing_critical}")
        print("  Try closing your IDE/VS Code, then re-run this script.")
        sys.exit(1)

    print("\n✓ All critical dependencies ready.")

    # -----------------------------------------------------------------------
    # Step 2: Run tests
    # -----------------------------------------------------------------------
    print("\n[2/2] Running v2 tests...")
    result = subprocess.run(
        [
            sys.executable, "-m", "pytest",
            "-v",
            "--tb=short",
            "--asyncio-mode=auto",
            "-p", "no:warnings",
        ] + TEST_MODULES,
        cwd=HERE,
    )

    print("\n" + "=" * 60)
    if result.returncode == 0:
        print("✓ ALL TESTS PASSED — Steps 1, 2, 3 complete")
    else:
        print("✗ SOME TESTS FAILED — see output above")
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
