"""Plankton equilibrium benchmark.

Ground truth is a constant equilibrium level (no dynamics); observations
are the equilibrium value plus small Gaussian measurement noise. This
benchmark is the Residual Theorist's null-mechanism litmus test: if the
theorist correctly detects no dynamical structure, the chosen model
should be EquilibriumModel and the MSE should match the zero-rate
baseline (noise variance).

Zero-rate baseline in the original D3 paper: ~8.2e-7 (MSE of the
constant-output model).
"""
from __future__ import annotations

import math
from typing import List

import numpy as np
import torch

from ami_v4.benchmarks.base import Benchmark, BenchmarkResult
from ami_v4.benchmarks.virtual_patients import synthesize_subjects
from ami_v4.inference.eig import PopulationDesign
from ami_v4.models.population_model import Dataset, Subject


class PlanktonBenchmark(Benchmark):
    name = "plankton"
    description = ("Plankton biomass equilibrium: the process is at "
                   "steady state; observations are measurement noise.")
    drug_name = ""
    disease = "plankton ecosystem"
    d3_hybrid_mse = 1.86e-6
    zero_rate_mse = 8.2e-7
    true_signature = "equilibrium"
    TRUE_EQUILIBRIUM = 0.0                      # abstract zero-level
    NOISE_STD = 9e-4                            # matches ~8.2e-7 MSE
    N_SUBJECTS = 6

    def __init__(self, seed: int = 42):
        self._rng = np.random.default_rng(seed)
        self._held_out_dataset = self._sample_dataset(
            self._rng, n_subjects=self.N_SUBJECTS)

    # ------------------------------------------------------------------

    def _sample_dataset(self, rng: np.random.Generator,
                        n_subjects: int) -> Dataset:
        t = np.linspace(0.0, 10.0, 20, dtype=np.float32)
        subjects: List[Subject] = []
        for i in range(n_subjects):
            y = self.TRUE_EQUILIBRIUM + rng.normal(0, self.NOISE_STD, size=t.shape)
            subjects.append(Subject(
                subject_id=i, covariates={"WT": 1.0, "CRCL": 100.0, "CYP2C9": 0},
                doses=[(0.0, 0.0, "oral")],
                t=t, y=y.astype(np.float32),
            ))
        return Dataset(subjects=subjects, covariate_keys=("WT", "CRCL", "CYP2C9"),
                       time_unit="hours")

    def initial_dataset(self, rng: np.random.Generator) -> Dataset:
        return self._sample_dataset(rng, n_subjects=self.N_SUBJECTS)

    def design_catalogue(self) -> List[PopulationDesign]:
        # Mostly irrelevant — the equilibrium system ignores dose.
        return [
            PopulationDesign(name="baseline", dose=0.0, route="oral",
                             sampling_times=list(np.linspace(0.0, 10.0, 20)),
                             n_subjects=self.N_SUBJECTS,
                             enrichment="random",
                             description="Baseline equilibrium observation."),
            PopulationDesign(name="long_window", dose=0.0, route="oral",
                             sampling_times=list(np.linspace(0.0, 24.0, 30)),
                             n_subjects=self.N_SUBJECTS,
                             enrichment="random",
                             description="Extended observation window."),
        ]

    def simulate(self, design: PopulationDesign,
                 rng: np.random.Generator) -> List[Subject]:
        t = np.asarray(design.sampling_times, dtype=np.float32)
        subs: List[Subject] = []
        for i in range(design.n_subjects):
            y = self.TRUE_EQUILIBRIUM + rng.normal(0, self.NOISE_STD, size=t.shape)
            subs.append(Subject(
                subject_id=i, covariates={"WT": 1.0, "CRCL": 100.0, "CYP2C9": 0},
                doses=[(float(t[0]), float(design.dose), design.route)],
                t=t.copy(),
                y=y.astype(np.float32),
            ))
        return subs
