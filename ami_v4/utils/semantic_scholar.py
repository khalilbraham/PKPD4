"""Semantic Scholar API client.

Uses the Graph API at https://api.semanticscholar.org/graph/v1.

Only the /paper/search endpoint is exercised here. Caches under
``~/.cache/ami_v4/s2/`` with a 7-day TTL. Gracefully returns an empty list
on transport failure.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import pathlib
import time
from dataclasses import dataclass, field
from typing import List, Optional

import requests


logger = logging.getLogger("ami_v4.s2")

CACHE_DIR = pathlib.Path(os.path.expanduser("~/.cache/ami_v4/s2"))
TTL_SECONDS = 7 * 24 * 3600
BASE = "https://api.semanticscholar.org/graph/v1"


@dataclass
class S2Paper:
    paper_id: str
    title: str
    abstract: str = ""
    year: Optional[int] = None
    citation_count: int = 0
    authors: List[str] = field(default_factory=list)
    source: str = "semantic_scholar"


def _cache_key(payload: dict) -> str:
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _cache_get(key: str) -> Optional[dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / f"{key}.json"
    if not p.exists():
        return None
    try:
        obj = json.loads(p.read_text())
        if time.time() - obj.get("t", 0) > TTL_SECONDS:
            return None
        return obj
    except Exception:
        return None


def _cache_put(key: str, data: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / f"{key}.json"
    try:
        p.write_text(json.dumps({"t": time.time(), "data": data}))
    except Exception:
        pass


class SemanticScholarAPI:
    """Minimal Semantic Scholar /paper/search client."""

    def __init__(self, api_key: Optional[str] = None, timeout_s: float = 10.0,
                 min_interval_s: float = 1.0):
        self.api_key = api_key or os.environ.get("S2_API_KEY")
        self.timeout_s = timeout_s
        self.min_interval_s = min_interval_s
        self._last_call = 0.0

    def _rate_limit(self) -> None:
        dt = time.time() - self._last_call
        if dt < self.min_interval_s:
            time.sleep(self.min_interval_s - dt)
        self._last_call = time.time()

    def search(self, query: str, max_results: int = 5) -> List[S2Paper]:
        key = _cache_key({"q": query, "n": max_results})
        hit = _cache_get(key)
        if hit is not None:
            return [S2Paper(**p) for p in hit["data"]]
        self._rate_limit()
        params = {
            "query": query,
            "limit": max_results,
            "fields": "title,abstract,year,citationCount,authors",
        }
        headers = {"x-api-key": self.api_key} if self.api_key else {}
        try:
            r = requests.get(f"{BASE}/paper/search",
                             params=params, headers=headers,
                             timeout=self.timeout_s)
            r.raise_for_status()
            data = r.json().get("data", [])
        except Exception as e:
            logger.info("Semantic Scholar search failed: %s", e)
            return []
        papers: List[S2Paper] = []
        for p in data:
            authors = [a.get("name", "") for a in (p.get("authors") or [])]
            papers.append(S2Paper(
                paper_id=p.get("paperId", ""),
                title=p.get("title", "") or "",
                abstract=p.get("abstract", "") or "",
                year=p.get("year"),
                citation_count=p.get("citationCount", 0) or 0,
                authors=[a for a in authors if a],
            ))
        _cache_put(key, [pp.__dict__ for pp in papers])
        return papers
