"""Benchmark abstract base class.

A ``Benchmark`` wraps a ground-truth population model + a pool of
virtual patients. Callers can:

  * ``initial_dataset()``  — return a seed Dataset with observations
                             under a baseline design
  * ``design_catalogue()`` — return a Sequence[PopulationDesign] for
                             the Experimentalist/Falsifier to choose from
  * ``simulate(design)``   — generate observations for a queried design
  * ``evaluate(posterior)``-> BenchmarkResult with MSE, mechanism recovery,
                             experiments used
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ami_v4.models.population_model import PopulationModel, Dataset, Subject
from ami_v4.inference.eig import PopulationDesign
from ami_v4.inference.posterior import Posterior
from ami_v4.inference.ode_solver import integrate_population


@dataclass
class BenchmarkResult:
    """Summary of final evaluation."""
    name: str
    mse_final: float
    mse_zero_rate: float
    mse_d3_hybrid: float
    mechanism_recovered: bool
    experiments_used: int
    notes: Dict[str, str] = field(default_factory=dict)


class Benchmark:
    """Abstract benchmark base class."""
    name: str = "base"
    description: str = ""
    drug_name: str = ""
    disease: str = ""
    d3_hybrid_mse: float = math.nan
    zero_rate_mse: float = math.nan
    true_signature: str = ""                  # PopulationModel.signature() for the true model

    def initial_dataset(self, rng: np.random.Generator) -> Dataset:
        raise NotImplementedError

    def design_catalogue(self) -> List[PopulationDesign]:
        raise NotImplementedError

    def simulate(self, design: PopulationDesign,
                 rng: np.random.Generator) -> List[Subject]:
        raise NotImplementedError

    def evaluate(self, posterior: Posterior,
                 experiments_used: int) -> BenchmarkResult:
        """Compute MSE of MAP predictions against fresh ground-truth data."""
        top = posterior.map()
        if top is None or not top.fitted:
            return BenchmarkResult(
                name=self.name, mse_final=math.inf,
                mse_zero_rate=self.zero_rate_mse,
                mse_d3_hybrid=self.d3_hybrid_mse,
                mechanism_recovered=False,
                experiments_used=experiments_used,
            )
        mse, cov = self._predictive_mse(top)
        recovered = self._mechanism_recovered(top)
        notes = {"map_signature": top.key,
                 "map_theta": ", ".join(f"{k}={v:.3g}"
                                       for k, v in top.fit_theta_pop.items())}
        if cov:
            notes.update({f"cov_{k}": f"{v:.3g}" for k, v in cov.items()})
        return BenchmarkResult(
            name=self.name, mse_final=mse,
            mse_zero_rate=self.zero_rate_mse,
            mse_d3_hybrid=self.d3_hybrid_mse,
            mechanism_recovered=recovered,
            experiments_used=experiments_used, notes=notes,
        )

    # ---- utilities each benchmark subclass can reuse ------------------

    def _predictive_mse(self, hypothesis) -> Tuple[float, Dict[str, float]]:
        """Integrate hypothesis on a fresh test pool and return MSE.

        Default implementation: integrates on the benchmark's
        ``_held_out_dataset`` attribute (set by subclasses in __init__).
        """
        test = getattr(self, "_held_out_dataset", None)
        if test is None:
            return math.inf, {}
        theta_pop_t = {n: torch.tensor(hypothesis.fit_theta_pop.get(
            n, hypothesis.model.default_theta_pop().get(n, 1.0)),
            dtype=torch.float32)
            for n in hypothesis.model.structural.param_names}
        extra_t = {n: torch.tensor(v, dtype=torch.float32)
                   for n, v in hypothesis.fit_extra.items()}
        phi_t = {n: torch.tensor(v, dtype=torch.float32)
                 for n, v in hypothesis.fit_phi.items()}
        with torch.no_grad():
            preds = integrate_population(hypothesis.model, theta_pop_t, test,
                                         phi=phi_t, extra_t=extra_t)
        diffs = []
        for p, s in zip(preds, test.subjects):
            y = np.asarray(s.y, dtype=np.float32)
            d = p.detach().cpu().numpy() - y
            diffs.append(d * d)
        all_d = np.concatenate(diffs)
        return float(all_d.mean()), {}

    def _mechanism_recovered(self, hypothesis) -> bool:
        """Default: exact structural signature match."""
        return hypothesis.model.structural.name == self.true_signature


def query_ground_truth(benchmark: Benchmark, design: PopulationDesign,
                       rng: np.random.Generator) -> List[Subject]:
    """Convenience: call benchmark.simulate while keeping rng consistent."""
    return benchmark.simulate(design, rng)
