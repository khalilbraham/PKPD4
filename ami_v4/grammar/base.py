"""Base classes for the three PMG layers.

Each layer exposes the same interface:

  sample(rng)              -> Component           draw a layer choice
  log_prob(component)      -> float               score under the layer prior
  complexity(component)    -> float               structural complexity penalty
  reweight(deltas)         -> Grammar             return layer with additive log-weight deltas
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Hashable

import numpy as np


def weighted_choice(log_weights: Dict[Hashable, float], rng: np.random.Generator) -> Hashable:
    """Sample from a dictionary of log-weights."""
    keys = list(log_weights.keys())
    lw = np.array([log_weights[k] for k in keys], dtype=np.float64)
    lw = lw - lw.max()
    w = np.exp(lw)
    w = w / w.sum()
    idx = int(rng.choice(len(keys), p=w))
    return keys[idx]


@dataclass(frozen=True)
class Component:
    """Identifier for a layer choice. Subclasses add layer-specific fields."""
    name: str


@dataclass
class PMGDerivation:
    """A full draw from the Population Mechanism Grammar.

    Carries the three component identifiers plus references to any
    concrete structural/covariate/statistical model instances produced.
    """
    structural_name: str
    covariate_name: str
    statistical_name: str

    def signature(self) -> str:
        return f"S:{self.structural_name}|C:{self.covariate_name}|E:{self.statistical_name}"
