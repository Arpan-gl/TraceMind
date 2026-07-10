"""
TraceMind v2 — GitHub Agent (SourceAdapter, AGENTS.md §4)

Implements SourceAdapter for GitHub repository search via the GitHub REST API.
Uses unauthenticated requests (rate limit: 10 req/min for search).
ASSUMPTION: At low volume (2-3 research runs/hour) the unauthenticated limit
is sufficient for v1.  If a GITHUB_TOKEN is set in environment, it's used
automatically to raise the limit to 30 req/min.

Input:  one sub-question
Output: list[SourceResult] — repos matching the query with name, description,
        stars, URL, and optionally the README snippet as full_text.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Optional

import httpx

from app.v2.config_loader import V2Config, get_v2_config
from app.v2.sources.source_adapter import SourceAdapter, SourceResult

logger = logging.getLogger(__name__)

_GITHUB_SEARCH_URL = "https://api.github.com/search/repositories"
_GITHUB_README_URL = "https://api.github.com/repos/{owner_repo}/readme"
_UA = "TraceMind-Research-Bot/1.0"


def _get_headers() -> dict:
    headers = {
        "User-Agent": _UA,
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    token = os.getenv("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


async def _fetch_readme_snippet(owner_repo: str, timeout: float) -> Optional[str]:
    """Fetch and decode the first 500 chars of a repo README."""
    import base64
    url = _GITHUB_README_URL.format(owner_repo=owner_repo)
    try:
        async with httpx.AsyncClient(timeout=timeout, headers=_get_headers()) as client:
            resp = await client.get(url)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            data = resp.json()
            encoded = data.get("content", "")
            # GitHub returns base64-encoded content
            raw = base64.b64decode(encoded.replace("\n", "")).decode("utf-8", errors="replace")
            return raw[:500].strip()
    except Exception as exc:
        logger.debug("README fetch failed for %s: %s", owner_repo, exc)
        return None


class GitHubAgent(SourceAdapter):
    """
    GitHub repository search SourceAdapter.

    Searches for repositories relevant to the query, enriching top results
    with a README snippet.
    """

    def __init__(self, cfg: Optional[V2Config] = None) -> None:
        self._cfg = cfg

    @property
    def source_type(self) -> str:
        return "github"

    async def search(self, query: str, *, max_results: int = 10) -> list[SourceResult]:
        cfg = self._cfg or get_v2_config()
        timeout = float(cfg.search.timeout_seconds)

        params = {
            "q": query,
            "sort": "stars",
            "order": "desc",
            "per_page": min(max_results, 30),
        }

        for attempt in range(2):
            try:
                async with httpx.AsyncClient(
                    timeout=timeout,
                    headers=_get_headers(),
                ) as client:
                    resp = await client.get(_GITHUB_SEARCH_URL, params=params)
                    resp.raise_for_status()
                    data = resp.json()

                items = data.get("items", [])
                results = []
                for repo in items[:max_results]:
                    owner_repo = repo.get("full_name", "")
                    result = SourceResult(
                        url=repo.get("html_url", ""),
                        title=repo.get("full_name", ""),
                        snippet=repo.get("description", "") or "",
                        source_type="github",
                        metadata={
                            "stars": repo.get("stargazers_count", 0),
                            "language": repo.get("language", ""),
                            "topics": repo.get("topics", []),
                            "updated_at": repo.get("updated_at", ""),
                            "owner_repo": owner_repo,
                        },
                        raw_score=float(repo.get("stargazers_count", 0)),
                    )
                    results.append(result)

                # Enrich top-3 results with README snippet
                readme_tasks = [
                    _fetch_readme_snippet(r.metadata["owner_repo"], timeout)
                    for r in results[:3]
                ]
                readmes = await asyncio.gather(*readme_tasks, return_exceptions=True)
                for result, readme in zip(results[:3], readmes):
                    if isinstance(readme, str) and readme:
                        result.full_text = readme

                return results

            except httpx.TimeoutException:
                if attempt == 0:
                    logger.warning("GitHub search timeout for %r, retrying...", query)
                    await asyncio.sleep(2.0)
                else:
                    logger.error("GitHub search timeout after retry for %r", query)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 403:
                    logger.warning("GitHub rate limit hit for %r", query)
                else:
                    logger.error("GitHub search HTTP error for %r: %s", query, exc)
                break
            except Exception as exc:
                logger.error("GitHub search failed for %r: %s", query, exc)
                break

        return []
