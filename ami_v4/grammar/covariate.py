"""Covariate grammar G_c — parameter ~ covariate laws.

A CovariateModel is a list of CovariateEffect entries, each of which
modifies a single theta_pop parameter based on a per-subject covariate
vector. Supported effect types:

  allometric        theta_i = theta_pop * (WT_i / WT_ref) ** exponent
  power_continuous  theta_i = theta_pop * (X_i / X_ref) ** exponent
  categorical       theta_i = theta_pop * (1 - coef * indicator)  (e.g. CYP2C9 variants)
  linear            theta_i = theta_pop * (1 + coef * (X_i - X_ref) / X_ref)
  none              theta_i = theta_pop

The grammar allows composition: multiple effects may target the same
parameter; they multiply (or add in log-space).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import reduce
import operator
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import sympy as sp
import torch

from .base import weighted_choice


# ---------------------------------------------------------------------------
# Effect records
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CovariateEffect:
    """One parameter-covariate relationship."""
    parameter: str          # which theta_pop key this modifies, e.g. "CL"
    covariate: str          # which covariate key in c_i, e.g. "WT" or "CYP2C9"
    kind: str               # "allometric" | "power" | "categorical" | "linear" | "none"
    exponent: float = 1.0   # fixed exponent (allometric=0.75 canonical; 'power' free)
    coef: float = 0.0       # categorical proportional effect or linear slope
    reference: float = 70.0 # allometric/linear reference value (70 for WT)
    # For effects with a learnable exponent/coef, ``free_param_name`` names the
    # scalar that the fitter will fit; None means the coefficient is fixed.
    free_param_name: Optional[str] = None

    def apply(self, base: torch.Tensor, covariate_vec: Dict[str, torch.Tensor],
              learned_params: Optional[Dict[str, torch.Tensor]] = None
              ) -> torch.Tensor:
        """Multiply ``base`` theta_pop by this effect for each subject in the batch."""
        if self.kind == "none":
            return base
        X = covariate_vec.get(self.covariate)
        if X is None:
            return base
        learned = learned_params or {}

        if self.kind == "allometric":
            exp = self.exponent
            return base * torch.pow(torch.clamp(X / self.reference, min=1e-6), exp)

        if self.kind == "power":
            if self.free_param_name and self.free_param_name in learned:
                exp = learned[self.free_param_name]
            else:
                exp = torch.tensor(self.exponent)
            return base * torch.pow(torch.clamp(X / self.reference, min=1e-6), exp)

        if self.kind == "categorical":
            # X is assumed to be a 0/1/2 count; coef is per-unit proportional effect.
            if self.free_param_name and self.free_param_name in learned:
                c = learned[self.free_param_name]
            else:
                c = torch.tensor(self.coef)
            return base * (1.0 - c * X)

        if self.kind == "linear":
            if self.free_param_name and self.free_param_name in learned:
                c = learned[self.free_param_name]
            else:
                c = torch.tensor(self.coef)
            return base * (1.0 + c * (X - self.reference) / self.reference)

        raise ValueError(f"Unknown covariate effect kind {self.kind!r}")

    def symbolic_multiplier(self) -> sp.Expr:
        """SymPy factor multiplying theta_pop for this effect.

        Matches :meth:`apply` up to clamp/numeric guards — tree mirrors the law.
        Learnable scalars become :class:`~sympy.core.symbol.Symbol` leaves.
        """
        X = sp.Symbol(self.covariate)
        ref = sp.Float(float(self.reference))
        if self.kind == "none":
            expr = sp.Integer(1)
            fn = sp.lambdify((), expr, modules='torch')
            return (fn, expr)
        if self.kind == "allometric":
            exp = sp.Float(float(self.exponent))
            expr = sp.Pow(X / ref, exp)
            fn = sp.lambdify((), expr, modules='torch')
            return (fn, expr)
        if self.kind == "power":
            if self.free_param_name:
                free_param = sp.Symbol(self.free_param_name)  
                expr = sp.Pow(X / ref, free_param)
                fn = sp.lambdify((), expr, modules='torch')
            else:
                exp = sp.Float(float(self.exponent))
                expr = sp.Pow(X / ref, exp)
                fn = sp.lambdify((), expr, modules='torch')
            return (fn, expr)
        if self.kind == "categorical":
            if self.free_param_name:
                free_param = sp.Symbol(self.free_param_name)
                expr = 1 - free_param * X
                fn = sp.lambdify((), expr, modules='torch')
            else:
                c = sp.Float(float(self.coef))
                expr = 1 - c * X
                fn = sp.lambdify((), expr, modules='torch')
            return (fn, expr)
        if self.kind == "linear":
            if self.free_param_name:
                c = sp.Symbol(self.free_param_name)
            else:
                c = sp.Float(float(self.coef))
            expr = 1 + c * (X - ref) / ref
            fn = sp.lambdify((), expr, modules='torch')
            return (fn, expr)
        raise ValueError(f"Unknown covariate effect kind {self.kind!r}")


# ---------------------------------------------------------------------------
# CovariateModel
# ---------------------------------------------------------------------------

@dataclass
class CovariateModel:
    """Composition of CovariateEffect entries.

    Two or more effects targeting the same parameter multiply.
    """
    name: str = "empty"
    effects: Tuple[CovariateEffect, ...] = ()

    def free_param_names(self) -> Tuple[str, ...]:
        return tuple(e.free_param_name for e in self.effects
                     if e.free_param_name is not None)

    def apply(self, theta_pop: Dict[str, torch.Tensor],
              covariate_vec: Dict[str, torch.Tensor],
              learned_params: Optional[Dict[str, torch.Tensor]] = None
              ) -> Dict[str, torch.Tensor]:
        """Return per-subject theta_i for every key in theta_pop.

        theta_pop values may be scalars or batch-size tensors; result is batch-size.
        """
        learned = learned_params or {}
        # Determine batch size from the first covariate tensor.
        if covariate_vec:
            batch = next(iter(covariate_vec.values())).shape[0]
        else:
            batch = 1

        out: Dict[str, torch.Tensor] = {}
        for name, base in theta_pop.items():
            if base.dim() == 0:
                base_b = base.expand(batch)
            else:
                base_b = base
            out[name] = base_b

        for eff in self.effects:
            if eff.parameter not in out:
                continue
            out[eff.parameter] = eff.apply(out[eff.parameter], covariate_vec,
                                           learned_params=learned)
        return out

    def complexity(self) -> float:
        # If multiple covariates are applied to the same parameter, we need to multiply their effects
        # individually then add the results
        by_param: Dict[str, List[CovariateEffect]] = defaultdict(list)
        for e in self.effects:
            if e.kind == "none":
                continue
            by_param[e.parameter].append(e)
        if not by_param:
            return 0.0
        total = 0.0
        for param, effs in by_param.items():
            t_sym = sp.Symbol(f"theta_{param}")
            factors = [e.symbolic_multiplier()[1] for e in effs]
            # Multiply effects for same covariate
            expr = t_sym * reduce(operator.mul, factors, sp.Integer(1))
            # Sum to the total complexity of the expression
            total += sum(0.5 for _ in sp.preorder_traversal(expr))
        return float(total)

    def signature(self) -> str:
        if not self.effects:
            return "empty"
        parts = [f"{e.parameter}~{e.kind}[{e.covariate}]" for e in self.effects]
        return "|".join(parts)


# ---------------------------------------------------------------------------
# Grammar over CovariateModel compositions
# ---------------------------------------------------------------------------

# Known "canonical" effect templates
_CANONICAL_EFFECTS = {
    "allometric_CL_WT": CovariateEffect(
        parameter="CL", covariate="WT", kind="allometric",
        exponent=0.75, reference=70.0,
    ),
    "allometric_V_WT": CovariateEffect(
        parameter="V", covariate="WT", kind="allometric",
        exponent=1.0, reference=70.0,
    ),
    "CYP2C9_CL": CovariateEffect(
        parameter="CL", covariate="CYP2C9", kind="categorical",
        coef=0.30, free_param_name="c_CYP2C9",
    ),
    "CRCL_CL": CovariateEffect(
        parameter="CL", covariate="CRCL", kind="power",
        exponent=1.0, reference=100.0, free_param_name="e_CRCL",
    ),
    "linear_WT_V": CovariateEffect(
        parameter="V", covariate="WT", kind="linear",
        coef=0.01, reference=70.0, free_param_name="s_WT_V",
    ),
}


@dataclass
class CovariateGrammar:
    """Finite grammar over CovariateModel compositions.

    The grammar stores a dict of named templates (subsets of canonical
    effects); sampling picks a template and returns the corresponding
    CovariateModel. LLM-proposed models may add novel compositions at
    runtime via :meth:`register`.
    """
    log_weights: Dict[str, float]
    templates: Dict[str, Tuple[str, ...]] = field(default_factory=dict)

    def register(self, name: str, effect_keys: Sequence[str],
                 log_weight: float = 0.0) -> None:
        self.templates[name] = tuple(effect_keys)
        self.log_weights[name] = log_weight

    def _materialise(self, name: str) -> CovariateModel:
        if name not in self.templates:
            raise KeyError(f"Unknown covariate model template {name!r}")
        keys = self.templates[name]
        effects = tuple(_CANONICAL_EFFECTS[k] for k in keys
                        if k in _CANONICAL_EFFECTS)
        return CovariateModel(name=name, effects=effects)

    def sample(self, rng: np.random.Generator) -> CovariateModel:
        name = weighted_choice(self.log_weights, rng)
        return self._materialise(name)

    def log_prob(self, model: CovariateModel) -> float:
        if model.name not in self.log_weights:
            return -np.inf
        lw = np.array(list(self.log_weights.values()))
        lw = lw - lw.max()
        w = np.exp(lw); w = w / w.sum()
        keys = list(self.log_weights.keys())
        idx = keys.index(model.name)
        return float(np.log(max(w[idx], 1e-30)))

    def by_name(self, name: str) -> CovariateModel:
        return self._materialise(name)

    def reweight(self, deltas: Dict[str, float]) -> "CovariateGrammar":
        new_lw = dict(self.log_weights)
        for k, v in deltas.items():
            if k in new_lw:
                new_lw[k] = new_lw[k] + float(v)
        return CovariateGrammar(log_weights=new_lw, templates=dict(self.templates))


def _default_covariate_grammar() -> CovariateGrammar:
    g = CovariateGrammar(log_weights={}, templates={})
    g.register("empty", (), log_weight=0.0)
    g.register("WT_CL", ("allometric_CL_WT",), log_weight=0.0)
    g.register("WT_CL_V", ("allometric_CL_WT", "allometric_V_WT"), log_weight=0.0)
    g.register("CYP_CL", ("CYP2C9_CL",), log_weight=0.0)
    g.register("WT_CL_CYP", ("allometric_CL_WT", "CYP2C9_CL"), log_weight=0.0)
    g.register("WT_CL_CYP_V", ("allometric_CL_WT", "allometric_V_WT", "CYP2C9_CL"),
               log_weight=0.0)
    g.register("CRCL_WT_CL", ("allometric_CL_WT", "CRCL_CL"), log_weight=0.0)
    return g


DEFAULT_COVARIATE_GRAMMAR = _default_covariate_grammar()
