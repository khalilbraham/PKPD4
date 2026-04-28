"""Population-aware expected information gain.

Key difference from v3 EIG: the design space now includes patient
*enrichment strategy* — which subpopulation to enroll — not just drug
regimen. A Design bundles both.

EIG estimator (NMC):

  EIG(x) = E_q(M) E_p(y | x, M)[ log p(y | x, M) - log sum_{M'} q(M') p(y | x, M') ]

with subject-level sampling conditioned on the enrichment strategy.
"""
from __future__ import annotations

import math
import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ami_v4.inference.posterior import Posterior, PopulationHypothesis
from ami_v4.inference.ode_solver import integrate_population


logger = logging.getLogger("ami_v4.eig")


# ---------------------------------------------------------------------------
# Design abstraction
# ---------------------------------------------------------------------------

@dataclass
class PopulationDesign:
    """A population-level experimental design.

    Attributes
    ----------
    name : str
    dose : float                         mg
    route : str                          "oral" | "iv"
    sampling_times : List[float]
    n_subjects : int
    enrichment : str                     "random" | "renal_impaired" |
                                         "poor_metabolizer" | "heavy_weight" | ...
    covariate_overrides : Dict[str, tuple[float, float]]
        Optional (lo, hi) ranges per covariate for synthesising a subject
        pool with this enrichment. Used by the virtual-patient sampler.
    description : str
    """
    name: str
    dose: float
    route: str
    sampling_times: List[float]
    n_subjects: int
    enrichment: str = "random"
    covariate_overrides: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    description: str = ""


def _gaussian_logpdf(y: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return -0.5 * ((y - mu) / sigma) ** 2 - torch.log(sigma) - 0.5 * math.log(2.0 * math.pi)


def _predict_for_design(h: PopulationHypothesis,
                        design: PopulationDesign,
                        rng: np.random.Generator
                        ) -> torch.Tensor:
    """Simulate one replicate of trajectories for a design under hypothesis h.

    Returns a tensor of shape (n_subjects, n_timepoints) of predicted means.
    """
    from ami_v4.benchmarks.virtual_patients import synthesize_subjects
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
    return torch.stack(preds, dim=0)  # (n_subjects, n_t)


def population_eig(design: PopulationDesign,
                   posterior: Posterior,
                   top_k: int = 5,
                   inner_samples: int = 8,
                   rng: Optional[np.random.Generator] = None,
                   ) -> float:
    """NMC estimate of EIG for a population design."""
    rng = rng or np.random.default_rng(0)
    atoms = posterior.top_k(top_k)
    weights = np.array([w for _, w in atoms], dtype=np.float64)
    weights = weights / max(weights.sum(), 1e-12)
    log_w = np.log(np.clip(weights, 1e-30, None))

    # Precompute predictive means per hypothesis.
    mus: List[torch.Tensor] = []
    kept_weights: List[float] = []
    for (h, w), lw in zip(atoms, log_w):
        if not h.fitted:
            continue
        try:
            mu = _predict_for_design(h, design, rng)  # (N, T)
        except Exception as e:
            logger.debug("EIG predict failed for %s (%s)", h.key, e)
            continue
        mus.append(mu)
        kept_weights.append(w)
    K = len(mus)
    if K < 2:
        return 0.0
    kept_weights = np.array(kept_weights) / max(sum(kept_weights), 1e-12)
    kept_log_w = np.log(np.clip(kept_weights, 1e-30, None))

    # Use a common residual SD for likelihood (shared scale; approximation).
    sigma = torch.tensor(0.3, dtype=torch.float32)

    eig_accum = 0.0
    for k in range(K):
        mu_k = mus[k]  # (N, T)
        # Sample y ~ N(mu_k, sigma^2) for S inner replicates.
        y_samples = mu_k.unsqueeze(0) + sigma * torch.randn(
            (inner_samples,) + mu_k.shape)
        # Compute log p(y | M_j) for each j.
        per_j = np.zeros((K, inner_samples), dtype=np.float64)
        for j in range(K):
            mu_j = mus[j]
            # Broadcast; collapse over (N, T).
            log_pdf = _gaussian_logpdf(y_samples, mu_j.unsqueeze(0), sigma)
            per_j[j, :] = log_pdf.reshape(inner_samples, -1).sum(dim=1).detach().numpy()
        log_p_k = per_j[k, :]
        with_w = per_j + kept_log_w[:, None]
        m = with_w.max(axis=0, keepdims=True)
        log_marg = (m + np.log(np.exp(with_w - m).sum(axis=0)))[0]
        eig_accum += float(kept_weights[k] * (log_p_k - log_marg).mean())
    return eig_accum


@dataclass
class DesignSelectionResult:
    design: PopulationDesign
    eig: float
    scores: Dict[str, float]


def select_population_design(designs: Sequence[PopulationDesign],
                             posterior: Posterior,
                             top_k: int = 5,
                             inner_samples: int = 8,
                             rng: Optional[np.random.Generator] = None,
                             ) -> DesignSelectionResult:
    rng = rng or np.random.default_rng(0)
    scores: Dict[str, float] = {}
    best: Optional[PopulationDesign] = None
    best_eig = -math.inf
    for d in designs:
        try:
            e = population_eig(d, posterior, top_k=top_k,
                               inner_samples=inner_samples, rng=rng)
        except Exception as ex:
            logger.warning("EIG failed for design %s: %s", d.name, ex)
            e = 0.0
        scores[d.name] = e
        if e > best_eig:
            best_eig = e
            best = d

    # Degenerate posterior: all EIGs are ≤ 0 (only 1 effective hypothesis).
    # Force exploration by picking a non-first design uniformly at random so
    # the experimentalist doesn't repeat the baseline every round.
    if best_eig <= 0.0 and len(designs) > 1:
        non_baseline = list(designs[1:])
        best = non_baseline[int(rng.integers(len(non_baseline)))]
        best_eig = 0.0

    return DesignSelectionResult(design=best, eig=best_eig, scores=scores)
