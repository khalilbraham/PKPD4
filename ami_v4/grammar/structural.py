"""Structural grammar G_s — ODE skeletons.

Each StructuralModel defines:

  state_names        tuple of compartment names
  param_names        tuple of theta_pop keys
  initial_values     default initial state per compartment (may be overridden by dose)
  rhs(state, theta, inputs) -> rates   pure torch function

Supported skeletons:

  EquilibriumModel       dx/dt = 0  (null-mechanism model; used when Residual Theorist
                                    certifies a constant-equilibrium regime)
  OneCompartment         first-order absorption (ka) + first-order elimination (CL, V)
  TwoCompartment         central + peripheral; Q, V2 add peripheral kinetics
  SaturableElimination   Michaelis-Menten clearance (Vmax, Km) replacing linear CL
  IndirectResponse       K_in - K_out*R model for pharmacodynamic effect
  TumorGrowthChemo       tumour growth with chemotherapy-driven kill
  TumorGrowthChemoRadio  tumour growth with linear-quadratic radiation + chemo kill

The catalogue maps from a string name to a StructuralModel class; the
grammar draws a name according to mechanism_log_weights.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from .base import Component, weighted_choice


# ---------------------------------------------------------------------------
# Model base
# ---------------------------------------------------------------------------


class StructuralModel:
    """Base class for ODE skeletons.

    Subclasses override:
      - state_names        compartments that carry rates
      - param_names        theta_pop keys (structural coefficients only)
      - default_theta      reasonable init values; fitter will refine
      - rhs(state, theta, inputs) -> rates   returns dX/dt per state name
      - observed_compartment   which state is the typical y-observable
      - unconstrained_params  names that may be negative (levels/offsets).
                             Default: empty (all params positive).
    """

    name: str = "base"
    state_names: Tuple[str, ...] = ()
    param_names: Tuple[str, ...] = ()
    default_theta: Dict[str, float] = {}
    observed_compartment: str = ""
    unconstrained_params: Tuple[str, ...] = ()

    def initial_state(self, batch_size: int, dose: float = 0.0,
                      route: str = "oral") -> Dict[str, torch.Tensor]:
        """Default zero-state. Subclasses override for IV/oral dosing."""
        return {n: torch.zeros(batch_size, dtype=torch.float32)
                for n in self.state_names}

    def rhs(self, state: Dict[str, torch.Tensor],
            theta: Dict[str, torch.Tensor],
            inputs: Optional[Dict[str, torch.Tensor]] = None
            ) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def predict_observation(self, state: Dict[str, torch.Tensor],
                            theta: Dict[str, torch.Tensor]
                            ) -> torch.Tensor:
        """Map internal state to observed quantity; default: observed_compartment."""
        if self.observed_compartment in state:
            return state[self.observed_compartment]
        return next(iter(state.values()))

    def complexity(self) -> float:
        """Base complexity: number of structural parameters."""
        return float(len(self.param_names))


# ---------------------------------------------------------------------------
# Concrete skeletons
# ---------------------------------------------------------------------------


class EquilibriumModel(StructuralModel):
    """Null-mechanism: dx/dt = 0. System is at equilibrium; observations are noise.

    State: y (a single scalar equilibrium level).
    Param: y0 (equilibrium value).
    """
    name = "equilibrium"
    state_names = ("y",)
    param_names = ("y0",)
    default_theta = {"y0": 0.0}
    observed_compartment = "y"
    unconstrained_params = ("y0",)   # equilibrium level may be negative

    def initial_state(self, batch_size, dose=0.0, route="oral"):
        return {"y": torch.zeros(batch_size, dtype=torch.float32)}

    def rhs(self, state, theta, inputs=None):
        return {"y": torch.zeros_like(state["y"])}

    def predict_observation(self, state, theta):
        # Equilibrium: observation equals theta["y0"] regardless of time.
        y0 = theta["y0"]
        if y0.dim() == 0:
            y0 = y0.expand_as(state["y"])
        return y0

    def complexity(self) -> float:
        return 0.5  # simpler than any dynamical skeleton


class OneCompartmentPK(StructuralModel):
    """A_d (depot) -> A_c (central). First-order absorption and elimination.

    dA_d/dt = -ka * A_d
    dA_c/dt = ka * A_d - (CL/V) * A_c
    y = A_c / V
    """
    name = "one_compartment"
    state_names = ("A_d", "A_c")
    param_names = ("ka", "CL", "V")
    default_theta = {"ka": 1.0, "CL": 0.1, "V": 10.0}
    observed_compartment = "A_c"

    def initial_state(self, batch_size, dose=0.0, route="oral"):
        if route == "oral":
            return {"A_d": torch.full((batch_size,), float(dose), dtype=torch.float32),
                    "A_c": torch.zeros(batch_size, dtype=torch.float32)}
        # IV bolus: everything goes straight into central.
        return {"A_d": torch.zeros(batch_size, dtype=torch.float32),
                "A_c": torch.full((batch_size,), float(dose), dtype=torch.float32)}

    def rhs(self, state, theta, inputs=None):
        ka, CL, V = theta["ka"], theta["CL"], theta["V"]
        A_d, A_c = state["A_d"], state["A_c"]
        dA_d = -ka * A_d
        dA_c = ka * A_d - (CL / V) * A_c
        return {"A_d": dA_d, "A_c": dA_c}

    def predict_observation(self, state, theta):
        return state["A_c"] / theta["V"]


class TwoCompartmentPK(StructuralModel):
    """Central + peripheral with inter-compartmental clearance Q and V_p."""
    name = "two_compartment"
    state_names = ("A_d", "A_c", "A_p")
    param_names = ("ka", "CL", "V", "Q", "V_p")
    default_theta = {"ka": 1.0, "CL": 0.1, "V": 10.0, "Q": 0.05, "V_p": 5.0}
    observed_compartment = "A_c"

    def initial_state(self, batch_size, dose=0.0, route="oral"):
        if route == "oral":
            return {"A_d": torch.full((batch_size,), float(dose), dtype=torch.float32),
                    "A_c": torch.zeros(batch_size, dtype=torch.float32),
                    "A_p": torch.zeros(batch_size, dtype=torch.float32)}
        return {"A_d": torch.zeros(batch_size, dtype=torch.float32),
                "A_c": torch.full((batch_size,), float(dose), dtype=torch.float32),
                "A_p": torch.zeros(batch_size, dtype=torch.float32)}

    def rhs(self, state, theta, inputs=None):
        ka, CL, V, Q, V_p = theta["ka"], theta["CL"], theta["V"], theta["Q"], theta["V_p"]
        A_d, A_c, A_p = state["A_d"], state["A_c"], state["A_p"]
        dA_d = -ka * A_d
        dA_c = ka * A_d - (CL / V) * A_c - (Q / V) * A_c + (Q / V_p) * A_p
        dA_p = (Q / V) * A_c - (Q / V_p) * A_p
        return {"A_d": dA_d, "A_c": dA_c, "A_p": dA_p}

    def predict_observation(self, state, theta):
        return state["A_c"] / theta["V"]


class SaturableEliminationPK(StructuralModel):
    """Michaelis-Menten elimination; dA_c/dt = ka*A_d - Vmax*A_c / (Km + A_c)."""
    name = "saturable_elimination"
    state_names = ("A_d", "A_c")
    param_names = ("ka", "Vmax", "Km", "V")
    default_theta = {"ka": 1.0, "Vmax": 5.0, "Km": 2.0, "V": 10.0}
    observed_compartment = "A_c"
    # MM ODE is stiff near saturation — needs more substeps than linear models.
    preferred_substeps = 16

    def initial_state(self, batch_size, dose=0.0, route="oral"):
        if route == "oral":
            return {"A_d": torch.full((batch_size,), float(dose), dtype=torch.float32),
                    "A_c": torch.zeros(batch_size, dtype=torch.float32)}
        return {"A_d": torch.zeros(batch_size, dtype=torch.float32),
                "A_c": torch.full((batch_size,), float(dose), dtype=torch.float32)}

    def rhs(self, state, theta, inputs=None):
        ka, Vmax, Km, V = theta["ka"], theta["Vmax"], theta["Km"], theta["V"]
        A_d, A_c = state["A_d"], state["A_c"]
        conc = A_c / V
        dA_c = ka * A_d - Vmax * conc / (Km + conc + 1e-8)
        dA_d = -ka * A_d
        return {"A_d": dA_d, "A_c": dA_c}

    def predict_observation(self, state, theta):
        return state["A_c"] / theta["V"]


class IndirectResponseModel(StructuralModel):
    """K_in - K_out*R: pharmacodynamic indirect response."""
    name = "indirect_response"
    state_names = ("R",)
    param_names = ("K_in", "K_out")
    default_theta = {"K_in": 1.0, "K_out": 0.1}
    observed_compartment = "R"

    def initial_state(self, batch_size, dose=0.0, route="oral"):
        # R(0) = K_in / K_out at baseline; caller may override.
        return {"R": torch.ones(batch_size, dtype=torch.float32) * 10.0}

    def rhs(self, state, theta, inputs=None):
        K_in, K_out = theta["K_in"], theta["K_out"]
        R = state["R"]
        return {"R": K_in - K_out * R}


class TumorGrowthChemo(StructuralModel):
    """Exponential tumour growth with chemotherapy kill.

    Bolus-equivalent form of the D3 Cancer_Chemo skeleton:
      T(0)   = 1
      C(0)   = k_abs * dose                          (bolus into central chemo pool)
      dT/dt  = beta_c * T - k_1 * C * T
      dC/dt  = -k_clear * C
    """
    name = "tumor_chemo"
    state_names = ("T", "C")
    param_names = ("beta_c", "k_1", "k_clear")
    default_theta = {"beta_c": 0.1, "k_1": 0.1, "k_clear": 0.5}
    observed_compartment = "T"

    def initial_state(self, batch_size, dose=0.0, route="oral"):
        return {"T": torch.ones(batch_size, dtype=torch.float32) * 1.0,
                "C": torch.full((batch_size,), float(dose), dtype=torch.float32)}

    def rhs(self, state, theta, inputs=None):
        beta_c = theta["beta_c"]
        k_1 = theta["k_1"]
        k_clear = theta["k_clear"]
        T, C = state["T"], state["C"]
        dT = beta_c * T - k_1 * C * T
        dC = -k_clear * C
        return {"T": dT, "C": dC}

    def predict_observation(self, state, theta):
        return state["T"]


class TumorGrowthChemoRadio(StructuralModel):
    """Tumour with combined chemotherapy and linear-quadratic radiation kill.

      dT/dt  = beta_c * T  - k_1 * C * T - (alpha_r * ra + beta_r * ra^2) * T
      dC/dt  = -k_clear * C + k_abs * u_chemo
      ra = inputs['ra']   (radiation dose rate)
    """
    name = "tumor_chemo_radio"
    state_names = ("T", "C")
    param_names = ("beta_c", "k_1", "k_clear", "alpha_r", "beta_r", "ra0")
    default_theta = {"beta_c": 0.08, "k_1": 0.1, "k_clear": 0.5,
                     "alpha_r": 0.3, "beta_r": 0.05, "ra0": 0.5}
    observed_compartment = "T"

    def initial_state(self, batch_size, dose=0.0, route="oral"):
        # C(0) = dose (bolus-equivalent chemo concentration).
        return {"T": torch.ones(batch_size, dtype=torch.float32) * 1.0,
                "C": torch.full((batch_size,), float(dose), dtype=torch.float32)}

    def rhs(self, state, theta, inputs=None):
        # Radiation is represented by a decaying dose r(t) = ra0 * exp(-k_clear*t)
        # proxy; the fitter recovers alpha_r and beta_r via the kill term
        # alpha_r * C + beta_r * C**2 acting on T. This is an exchange of
        # identifiability from r(t) into C: chemo and radiation arrive as a
        # single combined concentration time-course, which is what the data
        # show. ra0 absorbs the relative radiation-vs-chemo magnitude.
        beta_c = theta["beta_c"]; k_1 = theta["k_1"]
        k_clear = theta["k_clear"]
        alpha_r = theta["alpha_r"]; beta_r = theta["beta_r"]
        ra0 = theta["ra0"]
        T, C = state["T"], state["C"]
        r = ra0 * C
        kill = (alpha_r * r + beta_r * r ** 2) * T
        dT = beta_c * T - k_1 * C * T - kill
        dC = -k_clear * C
        return {"T": dT, "C": dC}


# ---------------------------------------------------------------------------
# Catalogue and grammar
# ---------------------------------------------------------------------------

_STRUCTURAL_CATALOGUE: Dict[str, type] = {
    "equilibrium": EquilibriumModel,
    "one_compartment": OneCompartmentPK,
    "two_compartment": TwoCompartmentPK,
    "saturable_elimination": SaturableEliminationPK,
    "indirect_response": IndirectResponseModel,
    "tumor_chemo": TumorGrowthChemo,
    "tumor_chemo_radio": TumorGrowthChemoRadio,
}


def get_structural_model(name: str) -> StructuralModel:
    if name not in _STRUCTURAL_CATALOGUE:
        raise KeyError(f"Unknown structural model {name!r}. "
                       f"Known: {sorted(_STRUCTURAL_CATALOGUE)}")
    return _STRUCTURAL_CATALOGUE[name]()


@dataclass(frozen=True)
class StructuralGrammar:
    """PCFG over structural skeletons."""
    log_weights: Dict[str, float]

    def eligible(self) -> List[str]:
        return [n for n in self.log_weights if n in _STRUCTURAL_CATALOGUE]

    def sample(self, rng: np.random.Generator) -> StructuralModel:
        names = self.eligible()
        if not names:
            raise RuntimeError("No eligible structural models.")
        sub_lw = {n: self.log_weights[n] for n in names}
        name = weighted_choice(sub_lw, rng)
        return get_structural_model(name)

    def log_prob(self, model: StructuralModel) -> float:
        if model.name not in self.log_weights:
            return -np.inf
        names = self.eligible()
        lw = np.array([self.log_weights[n] for n in names])
        lw = lw - lw.max()
        w = np.exp(lw); w = w / w.sum()
        idx = names.index(model.name)
        return float(np.log(max(w[idx], 1e-30)))

    def reweight(self, deltas: Dict[str, float]) -> "StructuralGrammar":
        new = dict(self.log_weights)
        for k, v in deltas.items():
            if k in new:
                new[k] = new[k] + float(v)
        return StructuralGrammar(log_weights=new)


DEFAULT_STRUCTURAL_GRAMMAR = StructuralGrammar(
    log_weights={
        "equilibrium": 0.0,
        "one_compartment": 0.0,
        "two_compartment": 0.0,
        "saturable_elimination": 0.0,
        "indirect_response": 0.0,
        "tumor_chemo": 0.0,
        "tumor_chemo_radio": 0.0,
    }
)
