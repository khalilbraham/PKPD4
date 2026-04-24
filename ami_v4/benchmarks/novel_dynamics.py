"""Novel-dynamics benchmark — addresses the D3 reviewer's knowledge-leakage critique.

> All simulated datasets (and the ODE parameters) used in this study were
> publicly available before GPT-4's knowledge cutoff date. It is likely
> that OpenAI trained GPT-4 on relevant literature, leading to a
> significant knowledge leakage issue.

This benchmark uses a synthetic ODE that does NOT correspond to any
published pharmacometric model. The dynamics are chosen so:
  * They are physically plausible (saturable feedback + delayed clearance)
  * They do not match any named primitive in any standard PK/PD textbook
  * Parameter values are randomised at construction time (not fixed)

The grammar therefore cannot rely on LLM memorisation of a specific
published mechanism.

The ground-truth model is a coupled 3-compartment system:

  dU/dt = theta_1 * (1 - U/K1) * U - theta_2 * V * U / (K2 + U)
  dV/dt = theta_3 * U^n / (Kh^n + U^n) - theta_4 * V
  dW/dt = theta_5 * V - theta_6 * W

observed: W. Parameters are drawn from narrow distributions on each
instantiation. Because this doesn't exist in the literature, the LLM
must actually discover the dynamics from data rather than retrieve them.
"""
from __future__ import annotations

import math
from typing import List

import numpy as np

from ami_v4.benchmarks.base import Benchmark
from ami_v4.inference.eig import PopulationDesign
from ami_v4.models.population_model import Dataset, Subject


def _rhs(s, theta):
    U, V, W = s["U"], s["V"], s["W"]
    t1, t2, t3, t4, t5, t6 = (theta["t1"], theta["t2"], theta["t3"],
                              theta["t4"], theta["t5"], theta["t6"])
    K1, K2, Kh, n = theta["K1"], theta["K2"], theta["Kh"], theta["n"]
    dU = t1 * (1.0 - U / K1) * U - t2 * V * U / (K2 + U + 1e-8)
    dV = t3 * (U ** n) / (Kh ** n + U ** n + 1e-8) - t4 * V
    dW = t5 * V - t6 * W
    return {"U": dU, "V": dV, "W": dW}


def _integrate(theta, t_eval, substeps=8):
    state = {"U": 0.5, "V": 0.1, "W": 0.0}
    ys = [state["W"]]
    t_cur = float(t_eval[0])
    for t_next in t_eval[1:]:
        dt = (float(t_next) - t_cur) / substeps
        for _ in range(substeps):
            k1 = _rhs(state, theta)
            s2 = {k: state[k] + 0.5 * dt * k1[k] for k in state}
            k2 = _rhs(s2, theta)
            s3 = {k: state[k] + 0.5 * dt * k2[k] for k in state}
            k3 = _rhs(s3, theta)
            s4 = {k: state[k] + dt * k3[k] for k in state}
            k4 = _rhs(s4, theta)
            state = {k: state[k] + (dt / 6.0) * (k1[k] + 2 * k2[k]
                                                 + 2 * k3[k] + k4[k])
                     for k in state}
            t_cur = t_cur + dt
        ys.append(state["W"])
    return np.asarray(ys, dtype=np.float32)


class NovelDynamicsBenchmark(Benchmark):
    """Out-of-distribution-from-literature 3-compartment benchmark."""
    name = "novel_dynamics"
    description = ("Non-literature coupled 3-compartment system with "
                   "logistic feedback, Hill activation, and cascade "
                   "clearance. Randomised parameters make LLM "
                   "memorisation infeasible.")
    drug_name = ""
    disease = ""
    d3_hybrid_mse = float("nan")     # no baseline
    zero_rate_mse = float("nan")
    true_signature = "novel_3c"
    N_SUBJECTS = 6

    def __init__(self, seed: int = 123):
        self._rng = np.random.default_rng(seed)
        # Randomise parameters within sensible ranges.
        self._theta = {
            "t1": float(self._rng.uniform(0.15, 0.30)),
            "t2": float(self._rng.uniform(0.8,  1.5)),
            "t3": float(self._rng.uniform(0.4,  0.8)),
            "t4": float(self._rng.uniform(0.10, 0.25)),
            "t5": float(self._rng.uniform(0.25, 0.45)),
            "t6": float(self._rng.uniform(0.15, 0.30)),
            "K1": float(self._rng.uniform(0.8,  1.3)),
            "K2": float(self._rng.uniform(0.3,  0.7)),
            "Kh": float(self._rng.uniform(0.2,  0.4)),
            "n":  float(self._rng.choice([2, 3, 4])),
        }
        self._noise = 0.02
        self._held_out_dataset = self._make_dataset(
            np.random.default_rng(seed + 1), self.default_design())

    def default_design(self) -> PopulationDesign:
        return PopulationDesign(
            name="baseline_novel", dose=1.0, route="oral",
            sampling_times=list(np.linspace(0.0, 20.0, 20)),
            n_subjects=self.N_SUBJECTS, enrichment="random",
            description="Baseline observation window for novel dynamics.",
        )

    def initial_dataset(self, rng) -> Dataset:
        return self._make_dataset(rng, self.default_design())

    def _make_dataset(self, rng, design) -> Dataset:
        subs = self.simulate(design, rng)
        return Dataset(subjects=subs,
                       covariate_keys=("WT", "CRCL", "CYP2C9"),
                       time_unit="hours")

    def design_catalogue(self) -> List[PopulationDesign]:
        base = self.default_design()
        return [
            base,
            PopulationDesign(
                name="long_window_novel", dose=1.0, route="oral",
                sampling_times=list(np.linspace(0.0, 40.0, 30)),
                n_subjects=self.N_SUBJECTS, enrichment="random",
                description="Extended window to observe cascade dynamics."),
            PopulationDesign(
                name="dense_early_novel", dose=1.0, route="oral",
                sampling_times=list(np.linspace(0.0, 6.0, 12)),
                n_subjects=self.N_SUBJECTS, enrichment="random",
                description="Early transient resolution."),
        ]

    def simulate(self, design, rng) -> List[Subject]:
        t = np.asarray(design.sampling_times, dtype=np.float32)
        subs: List[Subject] = []
        for i in range(design.n_subjects):
            y_true = _integrate(self._theta, t)
            y = y_true + rng.normal(0, self._noise, y_true.shape).astype(np.float32)
            subs.append(Subject(
                subject_id=i,
                covariates={"WT": float(rng.uniform(60, 90)),
                            "CRCL": float(rng.uniform(70, 120)),
                            "CYP2C9": float(rng.choice([0, 1]))},
                doses=[(float(t[0]), float(design.dose), design.route)],
                t=t.copy(), y=y.astype(np.float32),
            ))
        return subs

    # Novel dynamics don't match any primitive in the grammar; we grade
    # purely on MSE. Mechanism recovery is reported as "structural
    # plausibility": did the MAP pick a dynamical (non-equilibrium) model?
    def _mechanism_recovered(self, hypothesis) -> bool:
        return hypothesis.model.structural.name != "equilibrium"
