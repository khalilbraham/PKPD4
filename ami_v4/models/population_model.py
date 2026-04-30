"""Hierarchical PopulationModel container and supporting data structures.

A PopulationModel is the Cartesian composition of three PMG draws:
  structural  — ODE skeleton
  covariate   — parameter ~ covariate law
  statistical — residual error + BSV (Omega)

It also carries ``theta_pop`` (point estimates of population parameters)
and optionally a LatentForce perturbation (injected by the Residual
Theorist).

This module is deliberately free of torch.nn dependencies: a PopulationModel
is a plain Python dataclass, and parameter tensors live in a sibling
FitResult after fitting.

A ``Subject`` is one individual with a covariate vector, dosing regimen,
and sparse observations. A ``Dataset`` is a list of Subjects plus metadata.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ami_v4.grammar.structural import StructuralModel
from ami_v4.grammar.covariate import CovariateModel
from ami_v4.grammar.statistical import StatisticalModel
from ami_v4.models.latent_force import LatentForce, NullForce


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class Subject:
    """One patient's time-series record.

    Attributes
    ----------
    subject_id : int
    covariates : Dict[str, float]   e.g. {"WT": 74.0, "CYP2C9": 1, "CRCL": 100}
    doses : List[Tuple[float, float, str]]
        Sequence of (time, amount, route) dosing events. ``route`` in
        {"oral", "iv"}.
    t : np.ndarray   sample times (shape (n_i,))
    y : np.ndarray   observed concentrations (or endpoints), shape (n_i,)
    """
    subject_id: int
    covariates: Dict[str, float]
    doses: List[Tuple[float, float, str]]
    t: np.ndarray
    y: np.ndarray

    def dose_inputs_fn(self, ka: Optional[float] = None,
                       ) -> Callable[[torch.Tensor], Dict[str, torch.Tensor]]:
        """Return an ``inputs(t)`` callable that produces bolus impulses.

        For oral dosing, we represent the bolus as a narrow-pulse infusion
        (smoothed delta) over a small window around each dose time. For
        simpler benchmarks, doses go straight into A_d at t=0 via
        ``initial_state``; this callable returns a zero-dict.
        """
        def inputs(t):
            # Default: no continuous infusion; doses are handled via
            # initial conditions per structural model.
            if torch.is_tensor(t):
                return {}
            return {}
        return inputs


@dataclass
class Dataset:
    """Population dataset: a list of Subjects."""
    subjects: List[Subject] = field(default_factory=list)
    covariate_keys: Tuple[str, ...] = ()
    time_unit: str = "hours"

    def __len__(self):
        return len(self.subjects)

    def covariate_tensor(self, keys: Optional[Sequence[str]] = None
                         ) -> Dict[str, torch.Tensor]:
        """Stack per-subject covariates into a dict of (n_subjects,) tensors."""
        keys = list(keys) if keys is not None else list(self.covariate_keys)
        out: Dict[str, torch.Tensor] = {}
        n = len(self.subjects)
        for k in keys:
            vals = [float(s.covariates.get(k, 0.0)) for s in self.subjects]
            out[k] = torch.tensor(vals, dtype=torch.float32)
        return out


# ---------------------------------------------------------------------------
# PopulationModel
# ---------------------------------------------------------------------------

@dataclass
class PopulationModel:
    """Hierarchical PK/PD model with three PMG layers."""
    structural: StructuralModel
    covariate: CovariateModel
    statistical: StatisticalModel
    theta_pop: Dict[str, float] = field(default_factory=dict)
    latent_force: LatentForce = field(default_factory=NullForce)
    # Extra free coefficients used by covariate effects.
    extra_params: Dict[str, float] = field(default_factory=dict)

    def signature(self) -> str:
        force_sig = self.latent_force.signature() if not isinstance(
            self.latent_force, NullForce) else "no_force"
        return (f"S:{self.structural.name}|"
                f"C:{self.covariate.signature()}|"
                f"E:{self.statistical.name}|"
                f"F:{force_sig}",
                f"CP:{self.complexity()}")

    def free_param_names(self) -> Tuple[str, ...]:
        """All learnable scalar parameter names across theta_pop + covariate coefs + force phi."""
        out: List[str] = []
        out.extend(self.structural.param_names)
        out.extend(self.covariate.free_param_names())
        out.extend(self.latent_force.parameters().keys())
        # Deduplicate, preserve order
        seen, uniq = set(), []
        for n in out:
            if n not in seen:
                uniq.append(n)
                seen.add(n)
        return tuple(uniq)

    def default_theta_pop(self) -> Dict[str, float]:
        """Merge structural default_theta with caller-supplied overrides."""
        out = dict(self.structural.default_theta)
        out.update(self.theta_pop)
        return out

    def complexity(self) -> float:
        """Sum of layer complexities + latent-force complexity."""
        return (self.structural.complexity()
                + self.covariate.complexity()
                + self.statistical.complexity()
                + self.latent_force.complexity())

    def has_bsv(self) -> bool:
        return self.statistical.random_effect.n_eta() > 0

    def copy_with(self, **overrides) -> "PopulationModel":
        data = dict(
            structural=self.structural,
            covariate=self.covariate,
            statistical=self.statistical,
            theta_pop=dict(self.theta_pop),
            latent_force=self.latent_force,
            extra_params=dict(self.extra_params),
        )
        data.update(overrides)
        return PopulationModel(**data)
