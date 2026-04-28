"""Vancomycin OOD benchmark — two-compartment IV pharmacokinetics.

Ground truth:
  A_c(0) = dose  (IV bolus into central),  A_p(0) = 0
  dA_c/dt = -(CL_i/V_i) * A_c - (Q/V_i) * A_c + (Q/V_p) * A_p
  dA_p/dt =   (Q/V_i)   * A_c - (Q/V_p) * A_p
  y = A_c / V_i

Per-subject parameters:
  CL_i = CL_pop * (WT_i/70)^0.75 * (CRCL_i/100)^0.9 * exp(eta_CL)
  V_i  = V_pop  * (WT_i/70)                           * exp(eta_V)
  eta_CL ~ N(0, 0.20^2),  eta_V ~ N(0, 0.15^2)

This benchmark is OOD: the seed set for 'vancomycin' explicitly excludes
two_compartment. The pipeline must discover the biexponential kinetics
(distribution phase + elimination phase) from the data.

D3-hybrid MSE: approximate one-compartment fit MSE (~0.95), which misses
the distribution phase at early time points.
"""
from __future__ import annotations

import math
from typing import List

import numpy as np

from ami_v4.benchmarks.base import Benchmark
from ami_v4.inference.eig import PopulationDesign
from ami_v4.models.population_model import Dataset, Subject


# Ground-truth population parameters
THETA = {
    "CL": 4.5,    # L/h
    "V":  20.0,   # L  (central)
    "Q":   8.0,   # L/h inter-compartmental clearance
    "V_p": 30.0,  # L  (peripheral)
}
OMEGA_CL   = 0.20
OMEGA_V    = 0.15
PROP_ERR   = 0.08   # 8 % proportional residual error
CRCL_COEF  = 0.90   # CRCL power exponent on CL


def _integrate_vancomycin(dose: float,
                          sampling_times: np.ndarray,
                          CL_i: float, V_i: float,
                          Q: float, V_p: float,
                          substeps: int = 20) -> np.ndarray:
    """RK4 for two-compartment IV PK.  Returns central concentration."""
    state = {"A_c": float(dose), "A_p": 0.0}
    ys = [state["A_c"] / V_i]
    t_cur = float(sampling_times[0])

    def rhs(s):
        A_c, A_p = s["A_c"], s["A_p"]
        dA_c = -(CL_i / V_i) * A_c - (Q / V_i) * A_c + (Q / V_p) * A_p
        dA_p =  (Q / V_i) * A_c - (Q / V_p) * A_p
        return {"A_c": dA_c, "A_p": dA_p}

    for t_next in sampling_times[1:]:
        dt = (float(t_next) - t_cur) / substeps
        for _ in range(substeps):
            k1 = rhs(state)
            s2 = {k: state[k] + 0.5*dt*k1[k] for k in state}
            k2 = rhs(s2)
            s3 = {k: state[k] + 0.5*dt*k2[k] for k in state}
            k3 = rhs(s3)
            s4 = {k: state[k] + dt*k3[k] for k in state}
            k4 = rhs(s4)
            state = {k: max(state[k] + (dt/6.0)*(k1[k]+2*k2[k]+2*k3[k]+k4[k]), 0.0)
                     for k in state}
            t_cur += dt
        ys.append(state["A_c"] / V_i)
    return np.asarray(ys, dtype=np.float32)


class VancomycinBenchmark(Benchmark):
    """OOD benchmark: vancomycin two-compartment IV PK.

    The correct structural model (two_compartment) is NOT in the seed set
    produced by _make_seed_models for this benchmark hint.  The system must
    discover the biexponential decline from the early distribution phase.
    """
    name = "vancomycin"
    description = (
        "Population IV PK of vancomycin with WT and CRCL covariates. "
        "True model: two_compartment IV. Seed set excludes two_compartment — "
        "the system must identify the biexponential distribution phase."
    )
    drug_name = "vancomycin"
    disease = "severe infection"
    d3_hybrid_mse = 0.95    # estimated one-compartment fit MSE (misses dist. phase)
    zero_rate_mse = math.nan
    true_signature = "two_compartment"

    N_SUBJECTS = 25
    SAMPLING = (0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0)

    def __init__(self, seed: int = 11):
        self._rng = np.random.default_rng(seed)
        self._held_out_dataset = self._make_dataset(
            rng=self._rng, design=self.default_design())

    def default_design(self) -> PopulationDesign:
        return PopulationDesign(
            name="baseline_vancomycin",
            dose=1000.0, route="iv",
            sampling_times=list(self.SAMPLING),
            n_subjects=self.N_SUBJECTS,
            enrichment="random",
            description="1 g IV bolus; sparse PK sampling including early distribution.",
        )

    def design_catalogue(self) -> List[PopulationDesign]:
        base = self.default_design()
        t = list(self.SAMPLING)
        t_dense_early = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0, 12.0, 24.0]
        return [
            base,
            PopulationDesign(
                name="dense_early_sampling",
                dose=1000.0, route="iv",
                sampling_times=t_dense_early,
                n_subjects=self.N_SUBJECTS, enrichment="random",
                description="Dense early sampling to expose the distribution phase."),
            PopulationDesign(
                name="high_dose_1500mg",
                dose=1500.0, route="iv",
                sampling_times=t, n_subjects=self.N_SUBJECTS,
                enrichment="random",
                description="1.5 g dose to amplify between-model differences."),
            PopulationDesign(
                name="renal_impaired_cohort",
                dose=1000.0, route="iv",
                sampling_times=t, n_subjects=self.N_SUBJECTS,
                enrichment="renal_impaired",
                description="Renal-impaired cohort to stress-test CRCL effect on CL."),
            PopulationDesign(
                name="heavy_weight_cohort",
                dose=1000.0, route="iv",
                sampling_times=t, n_subjects=self.N_SUBJECTS,
                enrichment="heavy_weight",
                description="Heavy-WT cohort to resolve allometric CL/V scaling."),
        ]

    def initial_dataset(self, rng: np.random.Generator) -> Dataset:
        return self._make_dataset(rng, self.default_design())

    def _make_dataset(self, rng: np.random.Generator,
                      design: PopulationDesign) -> Dataset:
        subs = self.simulate(design, rng)
        return Dataset(subjects=subs,
                       covariate_keys=("WT", "CRCL"),
                       time_unit="hours")

    def simulate(self, design: PopulationDesign,
                 rng: np.random.Generator) -> List[Subject]:
        from ami_v4.benchmarks.virtual_patients import ENRICHMENT_PROFILES
        profile = ENRICHMENT_PROFILES.get(design.enrichment,
                                          ENRICHMENT_PROFILES["random"])
        eta_rng = np.random.default_rng(rng.integers(0, 1 << 31))
        t = np.asarray(design.sampling_times, dtype=np.float32)
        subs: List[Subject] = []
        for i in range(design.n_subjects):
            WT   = float(rng.uniform(profile["WT"][0], profile["WT"][1]))
            CRCL = float(rng.uniform(profile["CRCL"][0], profile["CRCL"][1]))

            eta_CL = float(eta_rng.normal(0, OMEGA_CL))
            eta_V  = float(eta_rng.normal(0, OMEGA_V))
            CL_i = (THETA["CL"]
                    * (WT / 70.0) ** 0.75
                    * (CRCL / 100.0) ** CRCL_COEF
                    * math.exp(eta_CL))
            V_i  = THETA["V"] * (WT / 70.0) * math.exp(eta_V)

            y_true = _integrate_vancomycin(
                dose=float(design.dose),
                sampling_times=t,
                CL_i=CL_i, V_i=V_i,
                Q=THETA["Q"], V_p=THETA["V_p"],
            )
            noise = rng.normal(
                0, np.clip(np.abs(y_true) * PROP_ERR, 1e-6, None),
                size=y_true.shape).astype(np.float32)
            subs.append(Subject(
                subject_id=i,
                covariates={"WT": WT, "CRCL": CRCL},
                doses=[(float(t[0]), float(design.dose), design.route)],
                t=t.copy(),
                y=(y_true + noise).astype(np.float32),
            ))
        return subs

    def _mechanism_recovered(self, hypothesis) -> bool:
        return hypothesis.model.structural.name == "two_compartment"
