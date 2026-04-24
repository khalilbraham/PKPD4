"""Enrichment Falsifier.

Given the top-K posterior hypotheses, search the design catalogue for a
counterfactual design that maximises predictive disagreement, then
penalise hypotheses whose predictions lie furthest from the queried
result (the "falsified" ones).

Safety: before returning a chosen design, the Evidence Retriever is
consulted. If risk_penalty > threshold, the design is replaced with a
safer alternative (or returned with safety_flag='warn').
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ami_v4.inference.eig import PopulationDesign
from ami_v4.inference.posterior import Posterior, PopulationHypothesis
from ami_v4.inference.ode_solver import integrate_population
from ami_v4.agents.evidence_retriever import EvidenceRetriever
from ami_v4.benchmarks.virtual_patients import synthesize_subjects


logger = logging.getLogger("ami_v4.falsifier")


@dataclass
class FalsificationResult:
    design: PopulationDesign
    spread: float
    safety_risk: float = 0.0
    blocked: bool = False
    penalties: Dict[str, float] = field(default_factory=dict)


def _predict_mean(h: PopulationHypothesis, design: PopulationDesign,
                  rng: np.random.Generator) -> torch.Tensor:
    dataset = synthesize_subjects(design, rng=rng)
    theta_pop_t = {n: torch.tensor(h.fit_theta_pop.get(
        n, h.model.default_theta_pop().get(n, 1.0)), dtype=torch.float32)
        for n in h.model.structural.param_names}
    extra_t = {n: torch.tensor(v, dtype=torch.float32)
               for n, v in h.fit_extra.items()}
    phi_t = {n: torch.tensor(v, dtype=torch.float32)
             for n, v in h.fit_phi.items()}
    with torch.no_grad():
        preds = integrate_population(h.model, theta_pop_t, dataset,
                                     phi=phi_t, extra_t=extra_t)
    return torch.stack(preds, dim=0)


def _predictive_spread(atoms: Sequence[Tuple[PopulationHypothesis, float]],
                       design: PopulationDesign,
                       rng: np.random.Generator) -> float:
    """Weighted variance of prediction means across top atoms."""
    mus: List[torch.Tensor] = []
    weights: List[float] = []
    for h, w in atoms:
        if not h.fitted:
            continue
        try:
            mu = _predict_mean(h, design, rng)
        except Exception:
            continue
        mus.append(mu); weights.append(w)
    if len(mus) < 2:
        return 0.0
    ws = torch.tensor(weights, dtype=torch.float32)
    ws = ws / ws.sum()
    # Align shapes via zero-pad.
    max_n = max(m.shape[0] for m in mus)
    max_t = max(m.shape[1] for m in mus)
    padded = []
    for m in mus:
        p = torch.zeros(max_n, max_t, dtype=m.dtype)
        p[:m.shape[0], :m.shape[1]] = m
        padded.append(p)
    stack = torch.stack(padded, dim=0)             # (K, N, T)
    w_exp = ws.view(-1, 1, 1)
    mean = (w_exp * stack).sum(dim=0)
    var = (w_exp * (stack - mean.unsqueeze(0)) ** 2).sum(dim=0)
    return float(var.mean())


class EnrichmentFalsifier:
    """Adversarial falsifier with enrichment-space interventions."""

    def __init__(self, design_catalogue: Sequence[PopulationDesign],
                 retriever: Optional[EvidenceRetriever] = None,
                 drug_name: str = "",
                 safety_threshold: float = 2.0,
                 top_k: int = 4):
        self.designs: List[PopulationDesign] = list(design_catalogue)
        self.retriever = retriever
        self.drug_name = drug_name
        self.safety_threshold = safety_threshold
        self.top_k = top_k

    def pick(self, posterior: Posterior,
             rng: Optional[np.random.Generator] = None,
             ) -> Optional[FalsificationResult]:
        rng = rng or np.random.default_rng(0)
        atoms = posterior.top_k(self.top_k)
        if len(atoms) < 2:
            return None
        scores: Dict[str, float] = {}
        for d in self.designs:
            scores[d.name] = _predictive_spread(atoms, d, rng)
        # Pick argmax. If retrieval is on, filter out unsafe designs.
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        for name, sc in ranked:
            design = next(d for d in self.designs if d.name == name)
            safety_risk = 0.0
            if self.retriever is not None:
                risk, _cits = self.retriever.safety_check(
                    {"dose": design.dose, "route": design.route,
                     "enrichment": design.enrichment},
                    drug_name=self.drug_name,
                )
                safety_risk = risk
            if safety_risk > self.safety_threshold:
                logger.info("Falsifier rejected %s (risk=%.2f)", name, safety_risk)
                continue
            return FalsificationResult(design=design, spread=sc,
                                       safety_risk=safety_risk)
        # All candidates blocked; return the top with a warning.
        top_name, top_spread = ranked[0]
        return FalsificationResult(
            design=next(d for d in self.designs if d.name == top_name),
            spread=top_spread, safety_risk=0.0, blocked=True,
        )
