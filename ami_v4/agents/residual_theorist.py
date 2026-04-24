"""Residual Theorist agent.

Takes a list of per-subject residual arrays and a fitted PopulationModel,
and returns one of three verdicts:

  null_mechanism   — residuals are i.i.d. noise; recommend the
                     EquilibriumModel and stop active querying.
  latent_force     — residuals carry systematic structure; propose a
                     symbolic latent force g(t, z; phi) with biological
                     justification grounded in retrieved literature.
  misspecification — propose a grammar expansion (new structural
                     compartment or new covariate).

When the LLM is unavailable (LLMResult.used_fallback), a deterministic
statistical diagnostic produces a best-effort verdict so the loop can
still make progress.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ami_v4.models.population_model import PopulationModel, Dataset
from ami_v4.models.latent_force import (
    LatentForce, NullForce, parse_latent_force,
)
from ami_v4.agents.evidence_retriever import EvidenceRetriever, Citation
from ami_v4.utils.llm_client import call_llm_json
from ami_v4.utils.prompts import (
    SYSTEM_RESIDUAL_THEORIST, USER_RESIDUAL_THEORIST,
)


logger = logging.getLogger("ami_v4.residual_theorist")


@dataclass
class TheoristVerdict:
    verdict: str                                # "null_mechanism" | "latent_force" | "misspecification"
    confidence: float = 0.5
    argument: str = ""
    proposed_force: Optional[str] = None
    affected_parameter: Optional[str] = None
    suggested_grammar_rule: Optional[str] = None
    covariate_to_add: Optional[str] = None
    citations: List[Citation] = field(default_factory=list)
    used_fallback: bool = False

    def as_latent_force(self) -> Optional[LatentForce]:
        if self.verdict != "latent_force" or not self.proposed_force:
            return None
        return parse_latent_force(self.proposed_force,
                                  target_parameter=self.affected_parameter)


def _residual_stats(residuals: List[np.ndarray]) -> Dict[str, float]:
    """Summary statistics used by the heuristic diagnostic."""
    if not residuals:
        return {"n_subjects": 0, "rmse": math.nan,
                "mean": math.nan, "std": math.nan,
                "autocorr1": math.nan,
                "per_subject_bias": math.nan,
                "max_abs": math.nan}
    flat = np.concatenate([np.asarray(r) for r in residuals])
    n = len(flat)
    mean = float(flat.mean()) if n else 0.0
    std = float(flat.std()) if n else 0.0
    rmse = float(np.sqrt(np.mean(flat ** 2))) if n else 0.0

    # Lag-1 autocorrelation pooled across subjects
    ac1 = 0.0
    denom = 0.0
    for r in residuals:
        r = np.asarray(r)
        if len(r) > 1:
            rm = r - r.mean()
            denom += float(np.sum(rm ** 2)) + 1e-12
            ac1 += float(np.sum(rm[:-1] * rm[1:]))
    autocorr1 = ac1 / denom if denom > 0 else 0.0

    per_subject_bias = float(np.std([r.mean() for r in residuals if len(r)]))
    max_abs = float(np.max(np.abs(flat))) if n else 0.0
    return {"n_subjects": len(residuals), "rmse": rmse, "mean": mean,
            "std": std, "autocorr1": autocorr1,
            "per_subject_bias": per_subject_bias, "max_abs": max_abs}


def _heuristic_verdict(stats: Dict[str, float]) -> TheoristVerdict:
    """Best-effort rule-based fallback when LLM is unavailable."""
    rmse = stats.get("rmse", 0.0)
    ac1 = stats.get("autocorr1", 0.0)
    per_subject = stats.get("per_subject_bias", 0.0)
    # Extreme tiny residuals + low autocorrelation => null-mechanism.
    if rmse < 5e-3 and abs(ac1) < 0.1 and per_subject < 5e-3:
        return TheoristVerdict(
            verdict="null_mechanism", confidence=0.8,
            argument=("Residuals have near-zero RMSE, near-zero autocorrelation, "
                      "and no per-subject bias; consistent with measurement "
                      "noise around an equilibrium."),
            used_fallback=True,
        )
    # Strong autocorrelation -> latent time-varying force.
    if abs(ac1) > 0.35:
        return TheoristVerdict(
            verdict="latent_force", confidence=0.6,
            argument=("Residuals exhibit lag-1 autocorrelation "
                      f"(r={ac1:.2f}); propose a smooth latent drift."),
            proposed_force="A*exp(-k*t)",
            affected_parameter="CL",
            used_fallback=True,
        )
    # Large per-subject bias -> likely missing covariate.
    if per_subject > 0.2 * max(rmse, 1e-6):
        return TheoristVerdict(
            verdict="misspecification", confidence=0.55,
            argument=("Per-subject residual means vary substantially; "
                      "likely missing covariate effect."),
            suggested_grammar_rule="add covariate CYP2C9 on CL",
            covariate_to_add="CYP2C9",
            used_fallback=True,
        )
    # Default: leave model unchanged.
    return TheoristVerdict(
        verdict="null_mechanism", confidence=0.3,
        argument="No strong residual structure detected; defaulting to null.",
        used_fallback=True,
    )


def _format_residual_stats(stats: Dict[str, float],
                           residuals: List[np.ndarray]) -> str:
    per_subj = []
    for i, r in enumerate(residuals[:8]):
        r = np.asarray(r)
        if r.size == 0:
            continue
        per_subj.append(f"  subj {i}: n={r.size}, mean={r.mean():.3g}, "
                        f"std={r.std():.3g}, max|r|={np.abs(r).max():.3g}")
    summary = (f"Pooled: RMSE={stats['rmse']:.3g} | "
               f"mean={stats['mean']:.3g} | "
               f"lag1 autocorr={stats['autocorr1']:.2f} | "
               f"per-subject bias std={stats['per_subject_bias']:.3g} | "
               f"max |r|={stats['max_abs']:.3g}")
    return summary + "\n" + "\n".join(per_subj)


class ResidualTheorist:
    """LLM-driven residual diagnosis with heuristic fallback."""

    def __init__(self, retriever: Optional[EvidenceRetriever] = None,
                 model: Optional[str] = None, use_llm: bool = True):
        self.retriever = retriever
        self.model = model
        self.use_llm = use_llm

    def diagnose(self, model: PopulationModel,
                 residuals: List[np.ndarray],
                 dataset: Optional[Dataset] = None,
                 drug: str = "",
                 disease: str = "") -> TheoristVerdict:
        stats = _residual_stats(residuals)

        # Pre-compute the heuristic diagnosis so we always have a fallback.
        heuristic = _heuristic_verdict(stats)

        if not self.use_llm:
            return heuristic

        # Retrieve supporting literature for the heuristic's direction.
        citations: List[Citation] = []
        if self.retriever is not None:
            if heuristic.verdict == "latent_force" and heuristic.proposed_force:
                citations = self.retriever.query(
                    mechanism=heuristic.proposed_force,
                    drug=drug, disease=disease, max_results=3,
                )
            elif heuristic.verdict == "misspecification":
                citations = self.retriever.query(
                    mechanism=heuristic.suggested_grammar_rule or "",
                    drug=drug, disease=disease, max_results=3,
                )

        evidence_block = self.retriever.format_for_prompt(citations) \
            if self.retriever is not None else "(retrieval disabled)"

        covariate_summary = ""
        if dataset is not None:
            keys = dataset.covariate_keys or tuple()
            if keys:
                lines = []
                for k in keys:
                    vals = [s.covariates.get(k, 0.0) for s in dataset.subjects]
                    if not vals:
                        continue
                    lines.append(f"  {k}: n={len(vals)}, "
                                 f"mean={np.mean(vals):.3g}, "
                                 f"std={np.std(vals):.3g}")
                covariate_summary = "\n".join(lines)
        if not covariate_summary:
            covariate_summary = "(no covariates provided)"

        user = USER_RESIDUAL_THEORIST.format(
            mechanism=model.signature(),
            residual_stats=_format_residual_stats(stats, residuals),
            covariate_summary=covariate_summary,
            retrieved_evidence=evidence_block,
        )
        result = call_llm_json(SYSTEM_RESIDUAL_THEORIST, user, model=self.model)
        if result.used_fallback or not result.data:
            verdict = heuristic
            verdict.citations = citations
            verdict.used_fallback = True
            return verdict

        data = result.data
        try:
            v = TheoristVerdict(
                verdict=str(data.get("verdict", "null_mechanism")),
                confidence=float(data.get("confidence", 0.5)),
                argument=str(data.get("argument", "")),
                proposed_force=data.get("proposed_force"),
                affected_parameter=data.get("affected_parameter"),
                suggested_grammar_rule=data.get("suggested_grammar_rule"),
                covariate_to_add=data.get("covariate_to_add"),
                citations=citations,
                used_fallback=False,
            )
            if v.verdict not in ("null_mechanism", "latent_force", "misspecification"):
                v.verdict = heuristic.verdict
                v.argument = v.argument or heuristic.argument
            return v
        except Exception as e:
            logger.warning("Residual Theorist parse failed: %s; using heuristic.", e)
            heuristic.citations = citations
            return heuristic
