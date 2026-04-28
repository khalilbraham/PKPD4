"""PKPD Specialist Seeding Agent.

Given the initial dataset (concentrations, covariates, dose, route) and the
drug/disease context, proposes a set of seed PopulationModels with written
rationale.  No benchmark name or true-model label is passed — the agent
reasons purely from data shape and pharmacometric domain knowledge.

Falls back to the generic benchmark-agnostic seed set when the LLM is
unavailable, so the pipeline always has a valid starting point.
"""
from __future__ import annotations

import logging
import math
from typing import List, Optional, Tuple

import numpy as np

from ami_v4.grammar.structural import get_structural_model
from ami_v4.grammar import StructuralGrammar, CovariateGrammar, StatisticalGrammar
from ami_v4.models.population_model import PopulationModel, Dataset
from ami_v4.agents.evidence_retriever import EvidenceRetriever
from ami_v4.utils.llm_client import call_llm_json
from ami_v4.utils.prompts import SYSTEM_SEEDING, USER_SEEDING


logger = logging.getLogger("ami_v4.seeding_agent")


# ---------------------------------------------------------------------------
# Data summariser
# ---------------------------------------------------------------------------

def _summarise_dataset(dataset: Dataset) -> Tuple[str, str, str]:
    """Return (route, doses_str, data_summary_str) from the initial dataset."""
    if not dataset.subjects:
        return "unknown", "unknown", "(no data)"

    # Route and dose from first subject (all subjects share design)
    first = dataset.subjects[0]
    route = first.doses[0][2] if first.doses else "oral"
    dose_vals = sorted({d[1] for s in dataset.subjects for d in s.doses})
    doses_str = ", ".join(f"{d:.4g} mg" for d in dose_vals)

    # Mean ± SD profile across subjects (aligned on shared time grid)
    t = np.asarray(first.t)
    ys = np.stack([np.asarray(s.y, dtype=np.float64) for s in dataset.subjects
                   if len(s.y) == len(t)], axis=0)
    if ys.shape[0] == 0:
        return route, doses_str, "(no aligned observations)"

    means = ys.mean(axis=0)
    sds   = ys.std(axis=0)

    lines = ["  t(h)   mean     SD"]
    for ti, m, s in zip(t, means, sds):
        lines.append(f"  {ti:5.1f}  {m:8.4f}  {s:8.4f}")

    # Additional shape diagnostics
    t_peak_idx = int(np.argmax(means))
    t_peak     = float(t[t_peak_idx])
    c_max      = float(means[t_peak_idx])
    c_last     = float(means[-1])
    t_last     = float(t[-1])

    # Terminal log-linear slope (last third of time points)
    n_term = max(2, len(t) // 3)
    t_term = t[-n_term:]
    m_term = np.clip(means[-n_term:], 1e-12, None)
    try:
        slope, _ = np.polyfit(t_term, np.log(m_term), 1)
        t_half_str = f"{-math.log(2)/slope:.2g} h" if slope < 0 else "n/a"
    except Exception:
        t_half_str = "n/a"

    cv_pct = float(sds.mean() / max(means.mean(), 1e-12) * 100)

    lines += [
        f"\n  Cmax ≈ {c_max:.4g} at t={t_peak:.1f} h",
        f"  C(t_last={t_last:.1f}h) ≈ {c_last:.4g}",
        f"  Apparent t½ (terminal log-linear) ≈ {t_half_str}",
        f"  Inter-subject CV ≈ {cv_pct:.1f}%",
    ]
    return route, doses_str, "\n".join(lines)


# ---------------------------------------------------------------------------
# Validator — only accepts grammar-valid names
# ---------------------------------------------------------------------------

_VALID_STRUCTURAL  = {
    "equilibrium", "one_compartment", "two_compartment",
    "saturable_elimination", "indirect_response",
    "tumor_chemo", "tumor_chemo_radio",
}
_VALID_COVARIATE   = {
    "empty", "WT_CL", "WT_CL_V", "CYP_CL",
    "WT_CL_CYP", "WT_CL_CYP_V", "CRCL_WT_CL",
}
_VALID_STATISTICAL = {
    "additive_no_bsv", "prop_no_bsv", "prop_diag_CL",
    "prop_diag_CL_V", "combined_diag_CL",
}


def _parse_seeds(
    data: dict,
    sg: StructuralGrammar,
    cg: CovariateGrammar,
    eg: StatisticalGrammar,
) -> List[Tuple[PopulationModel, str]]:
    out: List[Tuple[PopulationModel, str]] = []
    for entry in (data.get("seeds") or []):
        s_name = str(entry.get("structural", ""))
        c_name = str(entry.get("covariate", "empty"))
        e_name = str(entry.get("statistical", "additive_no_bsv"))
        rationale = str(entry.get("rationale", ""))
        if s_name not in _VALID_STRUCTURAL:
            logger.info("Seeding agent: unknown structural %r — skipped", s_name)
            continue
        if c_name not in _VALID_COVARIATE:
            logger.info("Seeding agent: unknown covariate %r — using empty", c_name)
            c_name = "empty"
        if e_name not in _VALID_STATISTICAL:
            logger.info("Seeding agent: unknown statistical %r — using additive_no_bsv", e_name)
            e_name = "additive_no_bsv"
        try:
            model = PopulationModel(
                structural=get_structural_model(s_name),
                covariate=cg.by_name(c_name),
                statistical=eg.by_name(e_name),
            )
            out.append((model, rationale))
        except Exception as exc:
            logger.debug("Seeding agent: could not build model %s|%s|%s: %s",
                         s_name, c_name, e_name, exc)
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _generic_seeds(sg: StructuralGrammar,
                   cg: CovariateGrammar,
                   eg: StatisticalGrammar) -> List[Tuple[PopulationModel, str]]:
    """Benchmark-agnostic fallback — one of each structural form."""
    # saturable_elimination excluded: it is the OOD target for phenytoin and
    # must be discovered from data (residuals/LLM), not provided as a seed.
    specs = [
        ("equilibrium",           "empty", "additive_no_bsv", "Null anchor."),
        ("one_compartment",       "empty", "prop_no_bsv",     "Basic 1-cpt oral/IV."),
        ("two_compartment",       "empty", "prop_no_bsv",     "2-cpt with distribution phase."),
        ("indirect_response",     "empty", "additive_no_bsv", "Indirect PD response."),
        ("tumor_chemo",           "empty", "additive_no_bsv", "Tumour growth + chemo kill."),
        ("tumor_chemo_radio",     "empty", "additive_no_bsv", "Tumour growth + chemo + radiation."),
    ]
    out = []
    for s, c, e, rat in specs:
        try:
            out.append((PopulationModel(
                structural=get_structural_model(s),
                covariate=cg.by_name(c),
                statistical=eg.by_name(e),
            ), rat))
        except Exception:
            pass
    return out


class PKPDSeedingAgent:
    """LLM-driven seed proposer.  Falls back to generic seeds when LLM unavailable."""

    def __init__(self,
                 model: Optional[str] = None,
                 retriever: Optional[EvidenceRetriever] = None,
                 use_llm: bool = True):
        self.model     = model
        self.retriever = retriever
        self.use_llm   = use_llm

    def propose(
        self,
        drug_name: str,
        disease: str,
        dataset: Dataset,
        sg: StructuralGrammar,
        cg: CovariateGrammar,
        eg: StatisticalGrammar,
        max_seeds: int = 8,
    ) -> List[Tuple[PopulationModel, str]]:
        """Return a list of (PopulationModel, rationale) pairs.

        Always includes the equilibrium null anchor.  Falls back to the
        generic seed set if the LLM is unavailable or returns unusable output.
        """
        fallback = _generic_seeds(sg, cg, eg)

        if not self.use_llm:
            logger.info("Seeding agent: LLM disabled — using generic seeds.")
            return fallback[:max_seeds]

        route, doses_str, data_summary = _summarise_dataset(dataset)

        evidence = "(retrieval disabled)"
        if self.retriever is not None:
            cits = self.retriever.query(
                mechanism="PK/PD mechanism", drug=drug_name,
                disease=disease, max_results=3)
            evidence = self.retriever.format_for_prompt(cits)

        covariate_keys = ", ".join(dataset.covariate_keys or ()) or "unknown"

        user = USER_SEEDING.format(
            drug_name=drug_name or "unknown",
            disease=disease or "unknown",
            route=route,
            doses=doses_str,
            covariate_keys=covariate_keys,
            n_subjects=len(dataset.subjects),
            data_summary=data_summary,
            retrieved_evidence=evidence,
        )

        result = call_llm_json(SYSTEM_SEEDING, user, model=self.model, cache=False)

        if result.used_fallback or not result.data:
            logger.info("Seeding agent: LLM call failed — using generic seeds.")
            return fallback[:max_seeds]

        reasoning = result.data.get("overall_reasoning", "")
        if reasoning:
            logger.info("Seeding agent reasoning: %s", reasoning)

        seeds = _parse_seeds(result.data, sg, cg, eg)

        if not seeds:
            logger.info("Seeding agent: no valid seeds parsed — using generic seeds.")
            return fallback[:max_seeds]

        # Guarantee the null anchor is always present.
        sigs = {m.signature() for m, _ in seeds}
        null_sig = fallback[0][0].signature()
        if null_sig not in sigs:
            seeds.insert(0, fallback[0])

        logger.info("Seeding agent proposed %d seeds.", len(seeds))
        return seeds[:max_seeds]
