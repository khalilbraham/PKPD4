"""Combined chemotherapy + radiation benchmark.

Ground truth: TumorGrowthChemoRadio with a linear-quadratic radiation kill.

  dT/dt = beta_c * T - k_1 * C * T - (alpha_r * ra + beta_r * ra^2) * T
  dC/dt = -k_clear * C + k_abs * u_chemo(t)
"""
from __future__ import annotations

import math
from typing import List

import numpy as np

from ami_v4.benchmarks.base import Benchmark
from ami_v4.inference.eig import PopulationDesign
from ami_v4.models.population_model import Dataset, Subject


TRUE_THETA = {
    "beta_c":  0.08, "k_1": 0.12,
    "k_clear": 0.5,  "k_abs": 0.5,
    "alpha_r": 0.30, "beta_r": 0.05,
}
NOISE_STD = 0.03


def _integrate_true(design: PopulationDesign,
                    chemo_rate: float, radio_rate: float,
                    infuse_window: tuple = (0.0, 4.0),
                    substeps: int = 4) -> np.ndarray:
    t_eval = np.asarray(design.sampling_times, dtype=np.float64)
    state = {"T": 1.0, "C": 0.0}
    beta = TRUE_THETA["beta_c"]; k1 = TRUE_THETA["k_1"]
    kcl = TRUE_THETA["k_clear"]; kabs = TRUE_THETA["k_abs"]
    ar  = TRUE_THETA["alpha_r"]; br  = TRUE_THETA["beta_r"]

    def rhs(s, t):
        u = chemo_rate if (infuse_window[0] <= t <= infuse_window[1]) else 0.0
        ra = radio_rate if (infuse_window[0] <= t <= infuse_window[1]) else 0.0
        kill = (ar * ra + br * ra ** 2) * s["T"]
        dT = beta * s["T"] - k1 * s["C"] * s["T"] - kill
        dC = -kcl * s["C"] + kabs * u
        return {"T": dT, "C": dC}

    ys = [state["T"]]
    t_cur = float(t_eval[0])
    for tn in t_eval[1:]:
        dt = (float(tn) - t_cur) / substeps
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


class ChemoRadioBenchmark(Benchmark):
    name = "chemo_radio"
    description = ("Combined chemotherapy + radiation treatment of a "
                   "growing tumour. True kill includes a linear-quadratic "
                   "radiation term plus chemo-proportional killing.")
    drug_name = "cisplatin + radiotherapy"
    disease = "solid tumor"
    d3_hybrid_mse = 0.135
    zero_rate_mse = math.nan
    true_signature = "tumor_chemo_radio"
    N_SUBJECTS = 6

    def __init__(self, seed: int = 11):
        self._rng = np.random.default_rng(seed)
        self._radio_rate = 0.5
        self._chemo_rate = 1.0
        self._infuse_window = (0.0, 4.0)
        self._held_out_dataset = self._make_dataset(self._rng,
                                                    self.default_design())

    def default_design(self) -> PopulationDesign:
        return PopulationDesign(
            name="baseline_chemoradio", dose=1.0, route="oral",
            sampling_times=list(np.linspace(0.0, 14.0, 15)),
            n_subjects=self.N_SUBJECTS, enrichment="random",
            description="Simultaneous chemo + radiation over first 4 hours.",
        )

    def initial_dataset(self, rng) -> Dataset:
        return self._make_dataset(rng, self.default_design())

    def _make_dataset(self, rng, design) -> Dataset:
        subs = self.simulate(design, rng)
        return Dataset(subjects=subs,
                       covariate_keys=("WT", "CRCL", "CYP2C9"),
                       time_unit="days")

    def design_catalogue(self) -> List[PopulationDesign]:
        out = [self.default_design()]
        out.append(PopulationDesign(
            name="radio_only", dose=0.0, route="oral",
            sampling_times=list(np.linspace(0.0, 14.0, 15)),
            n_subjects=self.N_SUBJECTS, enrichment="random",
            description="Radiation only — disentangle radio kill."))
        out.append(PopulationDesign(
            name="chemo_only", dose=1.0, route="oral",
            sampling_times=list(np.linspace(0.0, 14.0, 15)),
            n_subjects=self.N_SUBJECTS, enrichment="random",
            description="Chemo only — disentangle chemo kill."))
        return out

    def simulate(self, design: PopulationDesign, rng) -> List[Subject]:
        t_eval = np.asarray(design.sampling_times, dtype=np.float32)
        chemo = float(design.dose) if "chemo" in design.name or design.name == "baseline_chemoradio" else 0.0
        radio = self._radio_rate if design.name in ("baseline_chemoradio",
                                                    "radio_only") else 0.0
        subs = []
        for i in range(design.n_subjects):
            y_true = _integrate_true(design, chemo, radio,
                                     infuse_window=self._infuse_window)
            y = y_true + rng.normal(0, NOISE_STD, y_true.shape).astype(np.float32)
            subs.append(Subject(
                subject_id=i,
                covariates={"WT": float(rng.uniform(55, 95)),
                            "CRCL": float(rng.uniform(70, 120)),
                            "CYP2C9": float(rng.choice([0, 1]))},
                doses=[(float(t_eval[0]), float(design.dose), design.route)],
                t=t_eval.copy(), y=y.astype(np.float32),
            ))
        return subs
