"""Symbolic latent force library.

A LatentForce injects an additive time-varying term into a specified
structural-model parameter. The Residual Theorist may propose a force of
known parametric form; the parser compiles it into a callable LatentForce
with learnable parameters phi.

Conceptually: dx/dt = f_M(x, u; theta) + g(t, z; phi) applied on the
parameter named ``target_parameter``.

Supported canonical forms:
  none:                g(t) = 0
  sinusoidal:          g(t) = A * sin(2*pi*t / period + phi)
  exponential_decay:   g(t) = A * exp(-k * t)
  linear_drift:        g(t) = A * t
  step_change:         g(t) = A if t > t_switch else 0

These cover the common patterns the theorist diagnoses from residuals:
circadian rhythms, one-off drift, compliance cliffs, acute tolerance.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

import torch


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------


class LatentForce:
    """Abstract additive perturbation on a structural parameter.

    Subclasses override ``parameters`` (the set of phi names with init values)
    and ``evaluate(t, phi)``.  ``target_parameter`` names the structural-model
    parameter the force perturbs (e.g. "CL").  A force with
    ``target_parameter=None`` perturbs the predicted observation directly.
    """
    kind: str = "base"

    def __init__(self, target_parameter: Optional[str] = None):
        self.target_parameter = target_parameter

    def parameters(self) -> Dict[str, float]:
        return {}

    def evaluate(self, t: torch.Tensor,
                 phi: Dict[str, torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError

    def complexity(self) -> float:
        return float(len(self.parameters()))

    def signature(self) -> str:
        return f"{self.kind}(target={self.target_parameter})"


class NullForce(LatentForce):
    kind = "none"

    def evaluate(self, t, phi):
        return torch.zeros_like(t) if t.dim() > 0 else torch.tensor(0.0)

    def complexity(self):
        return 0.0


class SinusoidalForce(LatentForce):
    """A * sin(2*pi*t/period + phi_shift). Period defaults to 24h (circadian)."""
    kind = "sinusoidal"

    def __init__(self, target_parameter: Optional[str] = None,
                 period: float = 24.0):
        super().__init__(target_parameter)
        self.period = float(period)

    def parameters(self):
        return {"A_force": 0.05, "phi_shift": 0.0}

    def evaluate(self, t, phi):
        A = phi["A_force"]
        phs = phi["phi_shift"]
        return A * torch.sin(2.0 * math.pi * t / self.period + phs)

    def signature(self):
        return f"sinusoidal(target={self.target_parameter}, period={self.period})"


class ExponentialDecayForce(LatentForce):
    """A * exp(-k*t); models fast-then-slow acute changes (e.g. induction)."""
    kind = "exponential_decay"

    def parameters(self):
        return {"A_force": 0.1, "k_force": 0.1}

    def evaluate(self, t, phi):
        return phi["A_force"] * torch.exp(-phi["k_force"] * torch.clamp(t, min=0.0))


class LinearDriftForce(LatentForce):
    """A * t — monotone drift in the parameter."""
    kind = "linear_drift"

    def parameters(self):
        return {"A_force": 0.01}

    def evaluate(self, t, phi):
        return phi["A_force"] * t


class StepChangeForce(LatentForce):
    """A * 1{t > t_switch}; captures compliance cliffs."""
    kind = "step_change"

    def __init__(self, target_parameter=None, t_switch=12.0):
        super().__init__(target_parameter)
        self.t_switch = float(t_switch)

    def parameters(self):
        return {"A_force": 0.1}

    def evaluate(self, t, phi):
        return phi["A_force"] * (t > self.t_switch).to(t.dtype)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def parse_latent_force(latex: str,
                       target_parameter: Optional[str] = None) -> LatentForce:
    """Parse a LaTeX-ish description into a LatentForce.

    Very small pattern matcher; supports:
      "A*sin(2*pi*t/24 + phi)"  -> SinusoidalForce(period=24)
      "A*exp(-k*t)"            -> ExponentialDecayForce
      "A*t"                    -> LinearDriftForce
      "A*step(t-12)"           -> StepChangeForce(t_switch=12)
      anything else            -> NullForce (best-effort fallback)
    """
    if not latex or latex.strip() == "":
        return NullForce(target_parameter)
    s = latex.strip().lower()
    if "sin" in s or "cos" in s:
        # Extract numeric period from 2*pi*t/<num>
        m = re.search(r"/\s*([0-9]+(?:\.[0-9]+)?)", s)
        period = float(m.group(1)) if m else 24.0
        return SinusoidalForce(target_parameter, period=period)
    if "exp" in s:
        return ExponentialDecayForce(target_parameter)
    if "step" in s or "heaviside" in s:
        m = re.search(r"t\s*[-+]\s*([0-9]+(?:\.[0-9]+)?)", s)
        t_switch = float(m.group(1)) if m else 12.0
        return StepChangeForce(target_parameter, t_switch=t_switch)
    if re.fullmatch(r"\s*a\s*\*?\s*t\s*", s):
        return LinearDriftForce(target_parameter)
    return NullForce(target_parameter)


# ---------------------------------------------------------------------------
# RHS augmentation helper
# ---------------------------------------------------------------------------

def augment_rhs_with_force(rhs_fn: Callable,
                           force: LatentForce,
                           target_param: str,
                           phi: Dict[str, torch.Tensor]
                           ) -> Callable:
    """Return a new rhs_fn that applies ``force`` additively on ``target_param``.

    Works by wrapping: when the inner rhs is invoked, the target structural
    parameter is transiently bumped by ``force(t)``.
    """
    def wrapped(state, theta, t, inputs=None):
        theta_aug = dict(theta)
        if target_param in theta_aug:
            theta_aug[target_param] = theta_aug[target_param] + force.evaluate(t, phi)
        return rhs_fn(state, theta_aug, inputs)
    return wrapped
