"""Lung Cancer + Chemotherapy benchmark.

True structural model: TumorGrowthChemo
  dT/dt = beta_c * T - k_1 * C * T
  dC/dt = -k_clear * C + k_abs * u(t)     u(t) = chemo infusion rate
  T(0)  = 1.0                              (normalised tumour)
  C(0)  = 0

Parameters chosen to match D3's Lung_Cancer env order of magnitude.
Chemo is delivered as a short infusion over the first few hours of the
observation window.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

from ami_v4.benchmarks.base import Benchmark
from ami_v4.benchmarks.virtual_patients import synthesize_subjects
from ami_v4.inference.eig import PopulationDesign
from ami_v4.models.population_model import Dataset, Subject


# Ground-truth parameters
TRUE_THETA = {
    "beta_c": 0.08,
    "k_1":    0.12,
    "k_clear":0.5,
    "k_abs":  0.5,
}
NOISE_STD = 0.03


def _chemo_input(t: float, dose_rate: float, start: float, stop: float) -> float:
    return dose_rate if (start <= t <= stop) else 0.0


def _integrate_true_tumor(design: PopulationDesign,
                          dose_rate: float,
                          infuse_window: tuple = (0.0, 4.0),
                          substeps: int = 4) -> np.ndarray:
    """Integrate the true tumor-chemo model for one subject."""
    t_eval = np.asarray(design.sampling_times, dtype=np.float64)
    T0, C0 = 1.0, 0.0
    state = {"T": T0, "C": C0}
    beta, k1, kcl, kabs = (TRUE_THETA["beta_c"], TRUE_THETA["k_1"],
                           TRUE_THETA["k_clear"], TRUE_THETA["k_abs"])

    def rhs(s, t):
        u = _chemo_input(t, dose_rate, *infuse_window)
        dT = beta * s["T"] - k1 * s["C"] * s["T"]
        dC = -kcl * s["C"] + kabs * u
        return {"T": dT, "C": dC}

    ys = [T0]
    t_cur = float(t_eval[0])
    # Ensure the integrator touches every t_eval point.
    for t_next in t_eval[1:]:
        dt = (float(t_next) - t_cur) / substeps
        for _ in range(substeps):
            k1v = rhs(state, t_cur)
            s2 = {k: state[k] + 0.5 * dt * k1v[k] for k in state}
            k2v = rhs(s2, t_cur + dt / 2)
            s3 = {k: state[k] + 0.5 * dt * k2v[k] for k in state}
            k3v = rhs(s3, t_cur + dt / 2)
            s4 = {k: state[k] + dt * k3v[k] for k in state}
            k4v = rhs(s4, t_cur + dt)
            state = {k: state[k] + (dt / 6.0) * (k1v[k] + 2 * k2v[k]
                                                 + 2 * k3v[k] + k4v[k])
                     for k in state}
            t_cur = t_cur + dt
        ys.append(state["T"])
    return np.asarray(ys, dtype=np.float32)


class LungCancerBenchmark(Benchmark):
    name = "lung_cancer"
    description = ("Tumour growth with chemotherapy. True structural "
                   "skeleton has exponential growth modulated by a "
                   "chemo-proportional kill term and first-order "
                   "absorption/clearance of chemo.")
    drug_name = "cisplatin"
    disease = "lung cancer"
    d3_hybrid_mse = 4.72
    zero_rate_mse = math.nan
    true_signature = "tumor_chemo"
    N_SUBJECTS = 6

    def __init__(self, seed: int = 7):
        self._rng = np.random.default_rng(seed)
        self._infuse_window = (0.0, 4.0)
        self._held_out_dataset = self._make_dataset(
            self._rng, self.default_design())

    def default_design(self) -> PopulationDesign:
        return PopulationDesign(
            name="baseline_chemo", dose=1.0, route="oral",
            sampling_times=list(np.linspace(0.0, 14.0, 15)),
            n_subjects=self.N_SUBJECTS, enrichment="random",
            description="Baseline chemo dose, two-week observation window.",
        )

    def initial_dataset(self, rng: np.random.Generator) -> Dataset:
        return self._make_dataset(rng, self.default_design())

    def _make_dataset(self, rng: np.random.Generator,
                      design: PopulationDesign) -> Dataset:
        subs = self.simulate(design, rng)
        return Dataset(subjects=subs,
                       covariate_keys=("WT", "CRCL", "CYP2C9"),
                       time_unit="days")

    def design_catalogue(self) -> List[PopulationDesign]:
        out = [self.default_design()]
        out.append(PopulationDesign(
            name="higher_dose", dose=2.0, route="oral",
            sampling_times=list(np.linspace(0.0, 14.0, 15)),
            n_subjects=self.N_SUBJECTS, enrichment="random",
            description="Double-dose chemotherapy."))
        out.append(PopulationDesign(
            name="late_sampling", dose=1.0, route="oral",
            sampling_times=list(np.linspace(0.0, 28.0, 20)),
            n_subjects=self.N_SUBJECTS, enrichment="random",
            description="Longer follow-up to resolve growth/kill competition."))
        out.append(PopulationDesign(
            name="low_dose_early", dose=0.5, route="oral",
            sampling_times=list(np.linspace(0.0, 10.0, 12)),
            n_subjects=self.N_SUBJECTS, enrichment="random",
            description="Low-dose short window: emphasises growth term."))
        return out

    def simulate(self, design: PopulationDesign,
                 rng: np.random.Generator) -> List[Subject]:
        t_eval = np.asarray(design.sampling_times, dtype=np.float32)
        subs: List[Subject] = []
        dose_rate = float(design.dose)
        for i in range(design.n_subjects):
            y_true = _integrate_true_tumor(design, dose_rate,
                                           infuse_window=self._infuse_window)
            y = y_true + rng.normal(0, NOISE_STD, size=y_true.shape).astype(np.float32)
            subs.append(Subject(
                subject_id=i,
                covariates={"WT": float(rng.uniform(55, 95)),
                            "CRCL": float(rng.uniform(70, 120)),
                            "CYP2C9": float(rng.choice([0, 1]))},
                doses=[(float(t_eval[0]), float(design.dose), design.route)],
                t=t_eval.copy(),
                y=y.astype(np.float32),
            ))
        return subs
