"""Evidence Retriever — PubMed + Semantic Scholar grounding.

Three entry points consumed by the rest of the system:

  query(mechanism, residual_pattern, drug, disease, max_results)
    -> List[Citation]
  ground_prior(grammar_rule, domain)
    -> (support_score, citations)           score in [-1, 1]
  safety_check(proposed_intervention, drug_name)
    -> (risk_penalty, citations)            nonnegative penalty

Scoring is deliberately coarse: we run a keyword overlap heuristic over
the retrieved abstracts rather than a full embedding model. That keeps
the retriever fast and deterministic enough for a reproducibility-first
pipeline, while still giving a meaningful bias toward literature-
supported mechanisms.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ami_v4.utils.pubmed_api import PubMedEUtils, PubMedPaper
from ami_v4.utils.semantic_scholar import SemanticScholarAPI, S2Paper


logger = logging.getLogger("ami_v4.evidence")


@dataclass
class Citation:
    title: str
    abstract: str
    year: Optional[int]
    source: str                    # "pubmed" or "s2"
    identifier: str                # PMID or paperId
    authors: List[str] = field(default_factory=list)

    def short(self) -> str:
        au = self.authors[0].split()[-1] if self.authors else "anon"
        return f"{au} ({self.year}, {self.source}:{self.identifier})"


def _tokenise(s: str) -> List[str]:
    return re.findall(r"[a-z0-9]{3,}", s.lower())


class EvidenceRetriever:
    """Retrieval & grounding layer."""

    # Canonical keyword dictionaries used for scoring.
    # Positive tokens raise the support score, negative tokens lower it.
    RULE_KEYWORDS: Dict[str, Tuple[List[str], List[str]]] = {
        # rule_name -> (positive_tokens, negative_tokens)
        "allometric_CL_WT": (
            ["allometric", "body", "weight", "clearance", "0.75"],
            ["adult", "no effect"],
        ),
        "CYP2C9_CL": (
            ["cyp2c9", "polymorphism", "warfarin", "clearance"],
            ["no association"],
        ),
        "CRCL_CL": (
            ["creatinine", "renal", "clearance", "drug"],
            ["hepatic only", "no renal"],
        ),
        "circadian_CL": (
            ["circadian", "diurnal", "rhythm", "cyp"],
            [],
        ),
        "tumor_growth_gompertz": (
            ["gompertz", "tumor", "growth"],
            [],
        ),
        "tumor_chemo_kill": (
            ["chemotherapy", "tumor", "kill", "pharmacodynamic"],
            [],
        ),
    }

    def __init__(self, pubmed_email: Optional[str] = None,
                 enabled: bool = True):
        self.enabled = enabled
        self.pubmed: Optional[PubMedEUtils] = None
        if enabled and pubmed_email:
            try:
                self.pubmed = PubMedEUtils(email=pubmed_email)
            except Exception as e:
                logger.warning("PubMed init failed: %s", e)
        self.s2 = SemanticScholarAPI() if enabled else None

    # ------------------------------------------------------------------

    def query(self, mechanism: str = "",
              residual_pattern: str = "",
              drug: str = "",
              disease: str = "",
              max_results: int = 5) -> List[Citation]:
        """Run combined PubMed + S2 search. Returns merged citations."""
        if not self.enabled:
            return []
        # Build a concise query from non-empty fields.
        terms = [t for t in [drug, disease, mechanism, residual_pattern] if t]
        if not terms:
            return []
        query = " ".join(terms)
        out: List[Citation] = []
        if self.pubmed is not None:
            for p in self.pubmed.search(query, max_results=max_results):
                out.append(Citation(title=p.title, abstract=p.abstract,
                                    year=p.year, source="pubmed",
                                    identifier=p.pmid, authors=p.authors))
        if self.s2 is not None:
            for p in self.s2.search(query, max_results=max_results):
                out.append(Citation(title=p.title, abstract=p.abstract,
                                    year=p.year, source="s2",
                                    identifier=p.paper_id, authors=p.authors))
        return out

    # ------------------------------------------------------------------

    def _score_overlap(self, citations: Sequence[Citation],
                       positive: Sequence[str],
                       negative: Sequence[str]) -> float:
        if not citations:
            return 0.0
        pos_tokens = set(_tokenise(" ".join(positive)))
        neg_tokens = set(_tokenise(" ".join(negative)))
        total = 0.0
        for c in citations:
            toks = set(_tokenise(c.title + " " + c.abstract))
            pos_hits = len(pos_tokens & toks)
            neg_hits = len(neg_tokens & toks)
            if pos_tokens:
                total += pos_hits / max(len(pos_tokens), 1)
            if neg_tokens:
                total -= neg_hits / max(len(neg_tokens), 1)
        # Average, clip to [-1, 1].
        score = total / max(len(citations), 1)
        return max(-1.0, min(1.0, score))

    def ground_prior(self, grammar_rule: str,
                     domain: str = "",
                     drug: str = "",
                     disease: str = "",
                     max_results: int = 5) -> Tuple[float, List[Citation]]:
        """Return (support_score, citations) for a grammar rule.

        support_score > 0 if the literature appears to support it, < 0 if
        it appears to contradict it, 0 if unknown.
        """
        if not self.enabled:
            return 0.0, []
        positive, negative = self.RULE_KEYWORDS.get(
            grammar_rule, (["mechanism", grammar_rule], []))
        query_terms = [t for t in [drug, disease, grammar_rule, domain] if t]
        citations = self.query(mechanism=grammar_rule, drug=drug,
                               disease=disease, max_results=max_results)
        score = self._score_overlap(citations, positive, negative)
        return score, citations

    # ------------------------------------------------------------------

    SAFETY_POS = ["toxicity", "adverse", "bleeding", "hemorrhage",
                  "hepatotoxicity", "cardiotoxicity", "nephrotoxicity",
                  "overdose", "death", "fatal"]

    def safety_check(self, proposed_intervention: Dict,
                     drug_name: str = "",
                     max_results: int = 5) -> Tuple[float, List[Citation]]:
        """Return (risk_penalty, citations).

        risk_penalty is nonnegative; scale is arbitrary but meaningful
        relative to EIG scale (penalise 0–5 on a plausible range).
        """
        if not self.enabled:
            return 0.0, []
        dose = proposed_intervention.get("dose", 0.0)
        enrichment = proposed_intervention.get("enrichment", "random")
        query = f"{drug_name} toxicity {enrichment} {dose} mg adverse"
        citations = self.query(mechanism="adverse event",
                               drug=drug_name, disease=enrichment,
                               max_results=max_results)
        score = self._score_overlap(citations, self.SAFETY_POS, [])
        # Convert to risk penalty: positive overlap -> high risk -> high penalty.
        risk = max(0.0, score) * 5.0
        return risk, citations

    # ------------------------------------------------------------------

    def format_for_prompt(self, citations: Sequence[Citation],
                          max_chars: int = 800) -> str:
        if not citations:
            return "(no relevant papers retrieved)"
        lines: List[str] = []
        running = 0
        for c in citations[:5]:
            entry = (f"- [{c.source}:{c.identifier}] {c.title} "
                     f"({c.year}). {c.abstract[:300]}")
            running += len(entry)
            lines.append(entry)
            if running > max_chars:
                break
        return "\n".join(lines)
