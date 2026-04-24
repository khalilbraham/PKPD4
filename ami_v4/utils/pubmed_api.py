"""PubMed E-utilities client.

Minimal wrapper around ``eutils.ncbi.nlm.nih.gov``:
  - ``esearch.fcgi`` to get PMIDs
  - ``efetch.fcgi`` (rettype=abstract, retmode=xml) to get titles + abstracts

We comply with NCBI's guidance:
  - include ``tool`` and ``email`` query parameters
  - limit to 3 requests/sec (no API key path)
  - retmax default 5

Results are cached under ``~/.cache/ami_v4/pubmed/<sha1>.json`` for 7 days.
If the network is unavailable we return an empty list without raising.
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
from xml.etree import ElementTree as ET

import requests


logger = logging.getLogger("ami_v4.pubmed")


CACHE_DIR = pathlib.Path(os.path.expanduser("~/.cache/ami_v4/pubmed"))
TTL_SECONDS = 7 * 24 * 3600
BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


@dataclass
class PubMedPaper:
    pmid: str
    title: str
    abstract: str = ""
    year: Optional[int] = None
    authors: List[str] = field(default_factory=list)
    source: str = "pubmed"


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
    payload = {"t": time.time(), "data": data}
    try:
        p.write_text(json.dumps(payload))
    except Exception:
        pass


class PubMedEUtils:
    """Small E-utilities client. Rate-limit compliant."""

    def __init__(self, email: str, tool: str = "ami_v4",
                 min_interval_s: float = 0.34, timeout_s: float = 10.0):
        if not email:
            raise ValueError("PubMed requires a contact email.")
        self.email = email
        self.tool = tool
        self.min_interval_s = min_interval_s
        self.timeout_s = timeout_s
        self._last_call = 0.0

    def _rate_limit(self) -> None:
        dt = time.time() - self._last_call
        if dt < self.min_interval_s:
            time.sleep(self.min_interval_s - dt)
        self._last_call = time.time()

    def _esearch(self, query: str, retmax: int) -> List[str]:
        self._rate_limit()
        params = {
            "db": "pubmed", "term": query, "retmax": retmax,
            "retmode": "json", "tool": self.tool, "email": self.email,
        }
        try:
            r = requests.get(f"{BASE}/esearch.fcgi", params=params,
                             timeout=self.timeout_s)
            r.raise_for_status()
            return r.json().get("esearchresult", {}).get("idlist", [])
        except Exception as e:
            logger.info("PubMed esearch failed: %s", e)
            return []

    def _efetch(self, pmids: List[str]) -> List[PubMedPaper]:
        if not pmids:
            return []
        self._rate_limit()
        params = {
            "db": "pubmed", "id": ",".join(pmids),
            "rettype": "abstract", "retmode": "xml",
            "tool": self.tool, "email": self.email,
        }
        try:
            r = requests.get(f"{BASE}/efetch.fcgi", params=params,
                             timeout=self.timeout_s)
            r.raise_for_status()
            return _parse_pubmed_xml(r.text)
        except Exception as e:
            logger.info("PubMed efetch failed: %s", e)
            return []

    def search(self, query: str, max_results: int = 5) -> List[PubMedPaper]:
        key = _cache_key({"q": query, "n": max_results})
        hit = _cache_get(key)
        if hit is not None:
            return [PubMedPaper(**p) for p in hit["data"]]
        pmids = self._esearch(query, max_results)
        papers = self._efetch(pmids)
        _cache_put(key, [p.__dict__ for p in papers])
        return papers


def _parse_pubmed_xml(xml_text: str) -> List[PubMedPaper]:
    papers: List[PubMedPaper] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return papers
    for art in root.iter("PubmedArticle"):
        pmid = (art.findtext(".//PMID") or "").strip()
        title = (art.findtext(".//ArticleTitle") or "").strip()
        # AbstractText may come in multiple "Label" sections.
        abstract_parts = [a.text or "" for a in art.iter("AbstractText")]
        abstract = "\n".join(x for x in abstract_parts if x).strip()
        year_s = art.findtext(".//PubDate/Year") or ""
        year = int(year_s) if year_s.isdigit() else None
        authors = []
        for au in art.iter("Author"):
            last = au.findtext("LastName") or ""
            first = au.findtext("ForeName") or au.findtext("Initials") or ""
            nm = f"{first} {last}".strip()
            if nm:
                authors.append(nm)
        if pmid and title:
            papers.append(PubMedPaper(pmid=pmid, title=title, abstract=abstract,
                                      year=year, authors=authors))
    return papers
