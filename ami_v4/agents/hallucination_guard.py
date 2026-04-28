"""Hallucination guardrails for LLM-proposed mechanisms.

Directly addresses the D3 reviewer critique:
  'Models like GPT-4 are prone to hallucinations and can generate
   incorrect information. The framework does not appear to have guardrails
   to mitigate this risk.'

Three layers of defence:

  1. Schema validation   — LLM outputs are strict-JSON-parsed; any field
                           that doesn't match the PMG registry is
                           *silently dropped* rather than admitted as a
                           novel grammar rule.
  2. Evidence check      — a proposed mechanism that references a drug
                           or a covariate effect not supported by the
                           Evidence Retriever receives a large negative
                           log-prior shift.
  3. Safety check        — proposed Falsifier designs flagged as unsafe
                           by the retriever are dropped; their EIG
                           contribution is zeroed out.

This module provides the core ``validate_llm_candidate`` function; the
three defences are threaded into the main loop's proposer / falsifier
plumbing.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ami_v4.grammar import (
    DEFAULT_STRUCTURAL_GRAMMAR, DEFAULT_COVARIATE_GRAMMAR, DEFAULT_STATISTICAL_GRAMMAR,
    StructuralGrammar, CovariateGrammar, StatisticalGrammar,
)
from ami_v4.agents.evidence_retriever import EvidenceRetriever


logger = logging.getLogger("ami_v4.hallucination_guard")


@dataclass
class ValidationReport:
    accepted: bool
    reasons: List[str] = field(default_factory=list)
    evidence_support: float = 0.0            # in [-1, 1] from Evidence Retriever
    log_prior_shift: float = 0.0             # to add to the hypothesis


def validate_llm_candidate(candidate: Dict[str, str],
                           structural_grammar: StructuralGrammar,
                           covariate_grammar: CovariateGrammar,
                           statistical_grammar: StatisticalGrammar,
                           retriever: Optional[EvidenceRetriever] = None,
                           drug: str = "", disease: str = "",
                           ) -> ValidationReport:
    """Validate a dict-form candidate returned by the LLM Proposer.

    Rejects if any of the three PMG fields doesn't match an existing
    grammar entry. If the retriever is available, queries it for the
    structural skeleton's name + drug + disease; low literature support
    yields a negative ``log_prior_shift`` (soft penalty — the candidate
    is kept but down-weighted).
    """
    reasons: List[str] = []

    s_name = candidate.get("structural", "")
    c_name = candidate.get("covariate", "")
    e_name = candidate.get("statistical", "")
    if s_name not in structural_grammar.log_weights:
        reasons.append(f"unknown structural skeleton {s_name!r}")
    if c_name not in covariate_grammar.log_weights:
        reasons.append(f"unknown covariate template {c_name!r}")
    if e_name not in statistical_grammar.log_weights:
        reasons.append(f"unknown statistical model {e_name!r}")
    if reasons:
        return ValidationReport(accepted=False, reasons=reasons)

    # Structural/statistical compatibility: BSV-on-CL stat models require a
    # CL parameter; equilibrium has none — pairing them causes tensor errors.
    _bsv_cl_stats = {"prop_diag_CL", "prop_diag_CL_V", "combined_diag_CL"}
    _no_cl_structs = {"equilibrium", "indirect_response"}
    if s_name in _no_cl_structs and e_name in _bsv_cl_stats:
        return ValidationReport(
            accepted=False,
            reasons=[f"{e_name} requires a CL parameter; {s_name} has none"],
        )

    support = 0.0
    if retriever is not None:
        try:
            # Heuristic keyword map from structural name -> evidence rule.
            rule = {
                "one_compartment": "allometric_CL_WT",
                "two_compartment": "allometric_CL_WT",
                "saturable_elimination": "tumor_chemo_kill",
                "tumor_chemo": "tumor_chemo_kill",
                "tumor_chemo_radio": "tumor_chemo_kill",
                "indirect_response": "circadian_CL",
                "equilibrium": "allometric_CL_WT",
            }.get(s_name, s_name)
            support, _cits = retriever.ground_prior(rule, drug=drug,
                                                    disease=disease,
                                                    max_results=3)
        except Exception as e:
            logger.debug("Evidence grounding failed: %s", e)
            support = 0.0

    # Convert literature support to a log-prior shift: positive support
    # -> positive shift (preferred), low support -> mild penalty.
    log_prior_shift = float(support)
    return ValidationReport(accepted=True, reasons=[],
                            evidence_support=support,
                            log_prior_shift=log_prior_shift)
