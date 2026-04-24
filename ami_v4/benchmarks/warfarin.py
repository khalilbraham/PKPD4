"""Warfarin PK benchmark — sparse population pharmacokinetics.

Ground truth:
  * One-compartment first-order absorption:
        dA_d/dt = -ka * A_d
        dA_c/dt =  ka * A_d - (CL_i / V_i) * A_c
        y = A_c / V_i
  * Per-subject clearance:
        CL_i = theta_CL * (WT_i/70)^0.75 * (1 - 0.35 * CYP2C9_i) * exp(eta_CL,i)
        V_i  = theta_V  * (WT_i/70)
        eta_CL ~ N(0, 0.3^2), proportional residual error 10%.

This is the hardest benchmark: the PMG must recover the correct
*covariate* skeleton (WT + CYP2C9), not just the structural one.
"""
from __future__ import annotations

import math
from typing import List

import numpy as np

from ami_v4.benchmarks.base import Benchmark
from ami_v4.inference.eig import PopulationDesign
from ami_v4.models.population_model import Dataset, Subject


# Ground-truth population parameters
THETA = {"ka": 1.0, "CL": 0.134, "V": 8.0}   # typical warfarin
OMEGA_CL = 0.3
ETA_SEED = 98765
PROP_ERR = 0.10

CYP2C9_COEF = 0.35


def _integrate_one_subject(dose: float, sampling_times: np.ndarray,
                           ka: float, CL_i: float, V_i: float,
                           substeps: int = 8) -> np.ndarray:
    state = {"A_d": dose, "A_c": 0.0}
    ys = [state["A_c"] / V_i]
    t_cur = float(sampling_times[0])
    for t_next in sampling_times[1:]:
        dt = (float(t_next) - t_cur) / substeps
        for _ in range(substeps):
            def rhs(s):
                dA_d = -ka * s["A_d"]
                dA_c = ka * s["A_d"] - (CL_i / V_i) * s["A_c"]
                return {"A_d": dA_d, "A_c": dA_c}
            k1 = rhs(state)
            s2 = {k: state[k] + 0.5 * dt * k1[k] for k in state}
            k2 = rhs(s2)
            s3 = {k: state[k] + 0.5 * dt * k2[k] for k in state}
            k3 = rhs(s3)
            s4 = {k: state[k] + dt * k3[k] for k in state}
            k4 = rhs(s4)
            state = {k: state[k] + (dt / 6.0) * (k1[k] + 2 * k2[k]
                                                 + 2 * k3[k] + k4[k])
                     for k in state}
            t_cur = t_cur + dt
        ys.append(state["A_c"] / V_i)
    return np.asarray(ys, dtype=np.float32)


class WarfarinBenchmark(Benchmark):
    name = "warfarin"
    description = ("Sparse-sample population PK of warfarin with WT and "
                   "CYP2C9 covariates; 30 subjects x ~4 samples each.")
    drug_name = "warfarin"
    disease = "thrombosis prophylaxis"
    d3_hybrid_mse = 0.647
    zero_rate_mse = math.nan
    true_signature = "one_compartment"
    N_SUBJECTS = 30
    DOSE_MG = 5.0
    SAMPLING = (1.0, 4.0, 12.0, 24.0, 48.0)

    def __init__(self, seed: int = 3):
        self._rng = np.random.default_rng(seed)
        self._held_out_dataset = self._make_dataset(
            rng=self._rng, design=self.default_design())

    def default_design(self) -> PopulationDesign:
        return PopulationDesign(
            name="baseline_warfarin",
            dose=self.DOSE_MG, route="oral",
            sampling_times=list(self.SAMPLING),
            n_subjects=self.N_SUBJECTS,
            enrichment="random",
            description="Single 5 mg oral dose; sparse PK sampling.",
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
                name="pm_enriched",
                dose=self.DOSE_MG, route="oral",
                sampling_times=list(self.SAMPLING),
                n_subjects=self.N_SUBJECTS, enrichment="poor_metabolizer",
                description="Enrich CYP2C9 *3/*3 to resolve CL covariate."),
            PopulationDesign(
                name="dense_early",
                dose=self.DOSE_MG, route="oral",
                sampling_times=list(np.linspace(0.25, 6.0, 10)),
                n_subjects=self.N_SUBJECTS, enrichment="random",
                description="Dense early sampling to identify absorption."),
            PopulationDesign(
                name="heavy_weight",
                dose=self.DOSE_MG, route="oral",
                sampling_times=list(self.SAMPLING),
                n_subjects=self.N_SUBJECTS, enrichment="heavy_weight",
                description="Enrich high-WT subjects to resolve allometric scaling."),
            PopulationDesign(
                name="renal_impaired",
                dose=self.DOSE_MG, route="oral",
                sampling_times=list(self.SAMPLING),
                n_subjects=self.N_SUBJECTS, enrichment="renal_impaired",
                description="Renal-impaired cohort to falsify CRCL effect."),
        ]

    def simulate(self, design, rng) -> List[Subject]:
        eta_rng = np.random.default_rng(rng.integers(0, 1 << 31))
        t = np.asarray(design.sampling_times, dtype=np.float32)
        subs: List[Subject] = []
        from ami_v4.benchmarks.virtual_patients import ENRICHMENT_PROFILES

        profile = ENRICHMENT_PROFILES.get(design.enrichment,
                                          ENRICHMENT_PROFILES["random"])
        for i in range(design.n_subjects):
            WT = float(rng.uniform(profile["WT"][0], profile["WT"][1]))
            if profile["CYP2C9"][2] == "choice":
                lo, hi = int(round(profile["CYP2C9"][0])), int(round(profile["CYP2C9"][1]))
                cyp = float(rng.choice(range(lo, hi + 1))) if hi >= lo else float(lo)
            else:
                cyp = 0.0
            CRCL = float(rng.uniform(profile["CRCL"][0], profile["CRCL"][1]))

            eta = float(eta_rng.normal(0, OMEGA_CL))
            CL_pop = THETA["CL"] * (WT / 70.0) ** 0.75 * (1.0 - CYP2C9_COEF * cyp)
            CL_i = CL_pop * math.exp(eta)
            V_i = THETA["V"] * (WT / 70.0)

            y_true = _integrate_one_subject(
                dose=float(design.dose), sampling_times=t,
                ka=THETA["ka"], CL_i=CL_i, V_i=V_i,
            )
            noise = rng.normal(0, np.clip(np.abs(y_true) * PROP_ERR, 1e-6, None),
                               size=y_true.shape).astype(np.float32)
            y = y_true + noise
            subs.append(Subject(
                subject_id=i,
                covariates={"WT": WT, "CRCL": CRCL, "CYP2C9": cyp},
                doses=[(float(t[0]), float(design.dose), design.route)],
                t=t.copy(),
                y=y.astype(np.float32),
            ))
        return subs

    # Override: success also requires CYP2C9 covariate recovery.
    def _mechanism_recovered(self, hypothesis) -> bool:
        struct_ok = hypothesis.model.structural.name in (
            "one_compartment", "two_compartment")
        cov_sig = hypothesis.model.covariate.signature()
        has_cyp = "CYP2C9" in cov_sig
        return struct_ok and has_cyp
