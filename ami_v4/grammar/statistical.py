"""Statistical grammar G_sigma — residual error + between-subject variability.

Two orthogonal dimensions:

  ResidualError
    additive      y = f + eps           eps ~ N(0, sigma^2)
    proportional  y = f * (1 + eps)     eps ~ N(0, sigma^2)
    combined      y = f + (f*sigma_p + sigma_a) * eps

  RandomEffect (BSV)
    none          theta_i = theta_pop
    diagonal      eta_k ~ N(0, omega_k^2); theta_i_k = theta_pop_k * exp(eta_k)
    block         eta ~ MVN(0, Omega);    theta_i = theta_pop * exp(eta)

The grammar carries a tuple of which theta_pop names carry BSV (e.g.
("CL", "V") means eta_CL and eta_V with a 2x2 Omega).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .base import weighted_choice


@dataclass(frozen=True)
class ResidualError:
    """Residual error model."""
    kind: str = "additive"            # additive | proportional | combined
    sigma_additive: float = 1.0
    sigma_proportional: float = 0.1

    def std(self, pred: torch.Tensor) -> torch.Tensor:
        """Return per-point std for the predicted mean pred."""
        if self.kind == "additive":
            return torch.full_like(pred, self.sigma_additive)
        if self.kind == "proportional":
            return torch.clamp(pred.abs(), min=1e-6) * self.sigma_proportional
        if self.kind == "combined":
            return torch.clamp(pred.abs(), min=1e-6) * self.sigma_proportional + self.sigma_additive
        raise ValueError(f"Unknown residual error kind {self.kind}")


@dataclass(frozen=True)
class RandomEffect:
    """Between-subject variability structure."""
    kind: str = "none"                              # none | diagonal | block
    eta_params: Tuple[str, ...] = ()                # which theta_pop keys carry BSV
    omega_diag: Tuple[float, ...] = ()              # diagonal SDs (log-normal scale)
    omega_off_diag: Tuple[Tuple[int, int, float], ...] = ()  # (i, j, rho) entries

    def n_eta(self) -> int:
        return len(self.eta_params)

    def sample_eta(self, n_subjects: int, rng: np.random.Generator) -> np.ndarray:
        """Draw n_subjects samples of eta vector. Returns (n_subjects, n_eta)."""
        n = self.n_eta()
        if n == 0:
            return np.zeros((n_subjects, 0))
        if self.kind == "none":
            return np.zeros((n_subjects, n))
        Omega = np.diag(np.asarray(self.omega_diag) ** 2)
        if self.kind == "block":
            for i, j, rho in self.omega_off_diag:
                Omega[i, j] = rho * self.omega_diag[i] * self.omega_diag[j]
                Omega[j, i] = Omega[i, j]
        # Make PSD.
        Omega = Omega + 1e-9 * np.eye(n)
        L = np.linalg.cholesky(Omega)
        z = rng.standard_normal((n_subjects, n))
        return z @ L.T


@dataclass
class StatisticalModel:
    """Combination of residual error and BSV."""
    name: str
    residual: ResidualError
    random_effect: RandomEffect = field(default_factory=RandomEffect)

    def complexity(self) -> float:
        base = {"additive": 1.0, "proportional": 1.0, "combined": 2.0}[self.residual.kind]
        eta_complexity = float(self.random_effect.n_eta())
        return base + eta_complexity


# ---------------------------------------------------------------------------
# Statistical grammar
# ---------------------------------------------------------------------------

@dataclass
class StatisticalGrammar:
    """Small finite set of canonical statistical model compositions."""
    log_weights: Dict[str, float]
    templates: Dict[str, StatisticalModel] = field(default_factory=dict)

    def register(self, model: StatisticalModel, log_weight: float = 0.0) -> None:
        self.templates[model.name] = model
        self.log_weights[model.name] = log_weight

    def sample(self, rng: np.random.Generator) -> StatisticalModel:
        name = weighted_choice(self.log_weights, rng)
        return self.templates[name]

    def log_prob(self, model: StatisticalModel) -> float:
        if model.name not in self.log_weights:
            return -np.inf
        lw = np.array(list(self.log_weights.values()))
        lw = lw - lw.max()
        w = np.exp(lw); w = w / w.sum()
        keys = list(self.log_weights.keys())
        idx = keys.index(model.name)
        return float(np.log(max(w[idx], 1e-30)))

    def by_name(self, name: str) -> StatisticalModel:
        return self.templates[name]

    def reweight(self, deltas: Dict[str, float]) -> "StatisticalGrammar":
        new = dict(self.log_weights)
        for k, v in deltas.items():
            if k in new:
                new[k] = new[k] + float(v)
        return StatisticalGrammar(log_weights=new, templates=dict(self.templates))


def _default_statistical_grammar() -> StatisticalGrammar:
    g = StatisticalGrammar(log_weights={}, templates={})
    g.register(StatisticalModel(
        name="additive_no_bsv",
        residual=ResidualError(kind="additive", sigma_additive=0.3),
        random_effect=RandomEffect(kind="none"),
    ))
    g.register(StatisticalModel(
        name="prop_no_bsv",
        residual=ResidualError(kind="proportional", sigma_proportional=0.1),
        random_effect=RandomEffect(kind="none"),
    ))
    g.register(StatisticalModel(
        name="prop_diag_CL",
        residual=ResidualError(kind="proportional", sigma_proportional=0.1),
        random_effect=RandomEffect(kind="diagonal", eta_params=("CL",),
                                   omega_diag=(0.3,)),
    ))
    g.register(StatisticalModel(
        name="prop_diag_CL_V",
        residual=ResidualError(kind="proportional", sigma_proportional=0.1),
        random_effect=RandomEffect(kind="diagonal", eta_params=("CL", "V"),
                                   omega_diag=(0.3, 0.2)),
    ))
    g.register(StatisticalModel(
        name="combined_diag_CL",
        residual=ResidualError(kind="combined",
                               sigma_additive=0.1, sigma_proportional=0.1),
        random_effect=RandomEffect(kind="diagonal", eta_params=("CL",),
                                   omega_diag=(0.3,)),
    ))
    return g


DEFAULT_STATISTICAL_GRAMMAR = _default_statistical_grammar()
