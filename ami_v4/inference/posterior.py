"""Sequential Monte Carlo posterior over PopulationModel particles.

Each particle is a PopulationHypothesis: a PopulationModel plus cached
fit results (theta_pop, phi, etas) and a log-unnormalised posterior score.

Score = log_prior_PMG(M) + log_evidence(D | M) + extra_penalty (critic, falsifier).

SMC steps:
  1. add_particles(pmodels)    — insert new proposals from sampler or LLM
  2. rescore(dataset)          — refit + evidence refresh on current data
  3. normalised_weights()      — softmax over scores
  4. effective_sample_size()   — diagnostic
  5. resample_stratified()     — duplicate high-weight particles when ESS collapses

For the AMI v4 main loop we keep particle counts modest (10-50) and
re-fit every round; this trades scale for diagnostic quality. The PMG
grammar is small enough that full re-fit is tractable.
"""
from __future__ import annotations

import math
import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ami_v4.models.population_model import PopulationModel


logger = logging.getLogger("ami_v4.posterior")


# ---------------------------------------------------------------------------
# Hypothesis record
# ---------------------------------------------------------------------------

@dataclass
class PopulationHypothesis:
    model: PopulationModel
    log_prior: float = 0.0
    log_evidence: float = 0.0
    extra_log_prior: float = 0.0              # critic/falsifier shifts
    nll: float = math.inf
    mse: float = math.inf
    n_data: int = 0
    source: str = "grammar"
    fitted: bool = False
    notes: Dict[str, str] = field(default_factory=dict)
    residuals: Optional[List[np.ndarray]] = None
    fit_theta_pop: Dict[str, float] = field(default_factory=dict)
    fit_extra: Dict[str, float] = field(default_factory=dict)
    fit_phi: Dict[str, float] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return self.model.signature()

    @property
    def log_unnormalised(self) -> float:
        return self.log_prior + self.log_evidence + self.extra_log_prior

    def summary(self) -> str:
        return (f"sig={self.key} "
                f"mse={self.mse:.4g} nll={self.nll:.1f} "
                f"lprior={self.log_prior:.2f} levid={self.log_evidence:.2f}")


def _logsumexp(xs: Iterable[float]) -> float:
    xs = [x for x in xs if math.isfinite(x)]
    if not xs:
        return float("-inf")
    m = max(xs)
    s = sum(math.exp(x - m) for x in xs)
    return m + math.log(s)


# ---------------------------------------------------------------------------
# Posterior container
# ---------------------------------------------------------------------------

class Posterior:
    """Dict-backed store of population hypotheses keyed on signature."""

    def __init__(self, min_weight: float = 1e-5):
        self._atoms: Dict[str, PopulationHypothesis] = {}
        self.min_weight = min_weight

    def __len__(self): return len(self._atoms)
    def __iter__(self): return iter(self._atoms.values())
    def __contains__(self, k: str): return k in self._atoms

    def get(self, key: str) -> Optional[PopulationHypothesis]:
        return self._atoms.get(key)

    def add(self, h: PopulationHypothesis) -> None:
        prev = self._atoms.get(h.key)
        if prev is None or h.log_unnormalised > prev.log_unnormalised:
            self._atoms[h.key] = h

    def atoms(self) -> List[PopulationHypothesis]:
        return list(self._atoms.values())

    def log_normaliser(self) -> float:
        return _logsumexp(h.log_unnormalised for h in self._atoms.values())

    def normalised_weights(self) -> Dict[str, float]:
        if not self._atoms:
            return {}
        Z = self.log_normaliser()
        if Z == float("-inf"):
            n = len(self._atoms); return {k: 1.0 / n for k in self._atoms}
        return {k: math.exp(h.log_unnormalised - Z)
                for k, h in self._atoms.items()}

    def entropy(self) -> float:
        w = self.normalised_weights()
        return -sum(p * math.log(max(p, 1e-300)) for p in w.values())

    def effective_size(self) -> float:
        return math.exp(self.entropy())

    def map(self) -> Optional[PopulationHypothesis]:
        if not self._atoms: return None
        return max(self._atoms.values(), key=lambda h: h.log_unnormalised)

    def top_k(self, k: int) -> List[Tuple[PopulationHypothesis, float]]:
        w = self.normalised_weights()
        items = [(self._atoms[key], wt) for key, wt in w.items()]
        items.sort(key=lambda iw: -iw[1])
        return items[:k]

    def prune(self, threshold: Optional[float] = None, keep_min: int = 2,
              max_size: Optional[int] = None) -> int:
        thr = threshold if threshold is not None else self.min_weight
        w = self.normalised_weights()
        # Sort descending so we always protect the top-keep_min atoms.
        ranked = sorted(w.items(), key=lambda kv: -kv[1])
        # Remove low-weight atoms beyond keep_min, then enforce max_size cap.
        cap = max_size if max_size is not None else len(ranked)
        effective_cap = max(cap, keep_min)
        to_remove = [k for i, (k, wt) in enumerate(ranked)
                     if i >= effective_cap or (i >= keep_min and wt < thr)]
        for k in to_remove: del self._atoms[k]
        return len(to_remove)

    def reweight_priors(self, prior_fn: Callable[["PopulationModel"], float]) -> None:
        """Recompute log_prior for every atom without refitting.

        Called after the LLM reweights the grammar so posterior weights
        reflect the updated grammar probabilities immediately, without the
        cost of a full rescore.
        """
        for h in self._atoms.values():
            try:
                h.log_prior = prior_fn(h.model)
            except Exception:
                pass

    def rescore(self, scorer: Callable[[PopulationHypothesis],
                                       PopulationHypothesis]) -> None:
        new: Dict[str, PopulationHypothesis] = {}
        for h in self._atoms.values():
            nh = scorer(h)
            new[nh.key] = nh
        self._atoms = new

    def report(self, top_k: int = 5) -> str:
        lines = [f"Posterior |support|={len(self)} "
                 f"H={self.entropy():.3f} "
                 f"ESS={self.effective_size():.2f}"]
        for i, (h, wt) in enumerate(self.top_k(top_k)):
            lines.append(f"  #{i+1} w={wt:.3f} {h.summary()}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# SMC variant — kept as a thin wrapper for now. Full particle system
# (resampling + proposals) is implemented in the main loop when needed.
# ---------------------------------------------------------------------------

class SMCPosterior(Posterior):
    """Thin SMC wrapper that tracks an ESS target and resamples when triggered.

    Sampling is done by LLM proposer / grammar draws in the outer loop;
    this class just monitors and prunes particles whose weight fall below
    the threshold — the SMC "selection" step. Proposal (mutation) is
    handled by the main loop.
    """
    def __init__(self, min_weight: float = 1e-4, ess_threshold: float = 2.0):
        super().__init__(min_weight=min_weight)
        self.ess_threshold = ess_threshold

    def should_resample(self) -> bool:
        return self.effective_size() < self.ess_threshold and len(self) > 1
