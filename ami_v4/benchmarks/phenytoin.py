"""Phenytoin OOD benchmark — saturable (Michaelis-Menten) elimination.

Ground truth:
  dA_d/dt = -ka * A_d
  dA_c/dt =  ka * A_d - Vmax_i * C / (Km + C),   C = A_c / V_i
  y = C

Per-subject parameters:
  Vmax_i = Vmax_pop * (WT_i/70)^0.75 * exp(eta_Vmax),  eta_Vmax ~ N(0, omega^2)
  V_i    = V_pop    * (WT_i/70)

This benchmark is OOD: the seed set used by _make_seed_models does NOT
include saturable_elimination. The pipeline must discover Michaelis-Menten
kinetics from the dose-nonlinearity visible in the multi-dose design.

D3-hybrid MSE: approximate one-compartment fit MSE at high dose (400 mg),
estimated at ~1.8 from typical single-compartment over-prediction at saturation.
"""
from __future__ import annotations

import math
from typing import List

import numpy as np

from ami_v4.benchmarks.base import Benchmark
from ami_v4.inference.eig import PopulationDesign
from ami_v4.models.population_model import Dataset, Subject


# Ground-truth population parameters
THETA = {"ka": 0.5, "Vmax": 7.0, "Km": 4.0, "V": 45.0}
OMEGA_VMAX = 0.30     # 30 % BSV on Vmax
PROP_ERR   = 0.10     # 10 % proportional residual error


def _integrate_phenytoin(dose: float,
                         sampling_times: np.ndarray,
                         ka: float, Vmax_i: float, Km: float, V_i: float,
                         substeps: int = 30) -> np.ndarray:
    """RK4 for Michaelis-Menten oral PK.  Returns concentration at each time."""
    state = {"A_d": float(dose), "A_c": 0.0}
    ys = [state["A_c"] / V_i]
    t_cur = float(sampling_times[0])
    for t_next in sampling_times[1:]:
        dt = (float(t_next) - t_cur) / substeps
        for _ in range(substeps):
            A_d, A_c = state["A_d"], state["A_c"]
            C = A_c / V_i
            dA_d = -ka * A_d
            dA_c = ka * A_d - Vmax_i * C / (Km + C + 1e-9)
            A_d2 = A_d + 0.5 * dt * dA_d
            A_c2 = A_c + 0.5 * dt * dA_c
            C2 = max(A_c2, 0.0) / V_i
            dA_d2 = -ka * A_d2
            dA_c2 = ka * A_d2 - Vmax_i * C2 / (Km + C2 + 1e-9)
            A_d3 = A_d + 0.5 * dt * dA_d2
            A_c3 = A_c + 0.5 * dt * dA_c2
            C3 = max(A_c3, 0.0) / V_i
            dA_d3 = -ka * A_d3
            dA_c3 = ka * A_d3 - Vmax_i * C3 / (Km + C3 + 1e-9)
            A_d4 = A_d + dt * dA_d3
            A_c4 = A_c + dt * dA_c3
            C4 = max(A_c4, 0.0) / V_i
            dA_d4 = -ka * A_d4
            dA_c4 = ka * A_d4 - Vmax_i * C4 / (Km + C4 + 1e-9)
            state["A_d"] = A_d + (dt / 6.0) * (dA_d + 2*dA_d2 + 2*dA_d3 + dA_d4)
            state["A_c"] = max(
                A_c + (dt / 6.0) * (dA_c + 2*dA_c2 + 2*dA_c3 + dA_c4), 0.0)
            t_cur += dt
        ys.append(state["A_c"] / V_i)
    return np.asarray(ys, dtype=np.float32)


class PhenytoinBenchmark(Benchmark):
    """OOD benchmark: phenytoin saturable-elimination PK.

    The correct structural model (saturable_elimination) is NOT in the seed
    set produced by _make_seed_models for this benchmark hint.
    """
    name = "phenytoin"
    description = (
        "Multi-dose oral phenytoin pharmacokinetics in epilepsy patients. "
        "Oral dosing at 100–400 mg. Sparse PK sampling over 24 h. "
        "Observed concentrations show apparent dose-dependent variability."
    )
    drug_name = "phenytoin"
    disease = "epilepsy"
    d3_hybrid_mse = 1.82     # estimated one-compartment fit MSE at mixed doses
    zero_rate_mse = math.nan
    true_signature = "saturable_elimination"

    N_SUBJECTS = 8
    SAMPLING = (1.0, 2.0, 4.0, 8.0, 12.0, 24.0)

    def __init__(self, seed: int = 7):
        self._rng = np.random.default_rng(seed)
        self._held_out_dataset = self._make_dataset(
            rng=self._rng, design=self.default_design())

    def default_design(self) -> PopulationDesign:
        return PopulationDesign(
            name="baseline_phenytoin",
            dose=200.0, route="oral",
            sampling_times=list(self.SAMPLING),
            n_subjects=self.N_SUBJECTS,
            enrichment="random",
            description="Single 200 mg oral dose; sparse PK sampling.",
        )

    def design_catalogue(self) -> List[PopulationDesign]:
        base = self.default_design()
        t = list(self.SAMPLING)
        return [
            base,
            PopulationDesign(
                name="low_dose_100mg",
                dose=100.0, route="oral",
                sampling_times=t, n_subjects=self.N_SUBJECTS,
                enrichment="random",
                description="100 mg dose — linear kinetics regime."),
            PopulationDesign(
                name="high_dose_400mg",
                dose=400.0, route="oral",
                sampling_times=t, n_subjects=self.N_SUBJECTS,
                enrichment="random",
                description="400 mg dose — higher exposure to characterise elimination."),
            PopulationDesign(
                name="dense_sampling",
                dose=200.0, route="oral",
                sampling_times=[0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 24.0],
                n_subjects=self.N_SUBJECTS,
                enrichment="random",
                description="Dense sampling to resolve absorption and elimination phases."),
            PopulationDesign(
                name="heavy_weight_400mg",
                dose=400.0, route="oral",
                sampling_times=t, n_subjects=self.N_SUBJECTS,
                enrichment="heavy_weight",
                description="High dose in heavy-weight subjects — high body-weight subgroup."),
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

            eta = float(eta_rng.normal(0, OMEGA_VMAX))
            Vmax_i = THETA["Vmax"] * (WT / 70.0) ** 0.75 * math.exp(eta)
            V_i    = THETA["V"]    * (WT / 70.0)

            y_true = _integrate_phenytoin(
                dose=float(design.dose),
                sampling_times=t,
                ka=THETA["ka"], Vmax_i=Vmax_i,
                Km=THETA["Km"], V_i=V_i,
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
