"""Population Mechanism Grammar (PMG).

Three typed layers composed into a full `PopulationModel`:

  G_s  structural   ODE skeleton (compartments, elimination, TMDD, indirect response).
  G_c  covariate    parameter ~ covariate maps (allometric WT scaling, CYP2C9 effects, ...).
  G_σ  statistical  residual error model + between-subject variability (Omega).

A `PopulationModel` is the Cartesian product of one draw from each layer plus a
parameter vector theta_pop and BSV covariance Omega.
"""
from .base import (
    PMGDerivation,
    Component,
    weighted_choice,
)
from .structural import (
    StructuralModel,
    StructuralGrammar,
    DEFAULT_STRUCTURAL_GRAMMAR,
)
from .covariate import (
    CovariateModel,
    CovariateGrammar,
    CovariateEffect,
    DEFAULT_COVARIATE_GRAMMAR,
)
from .statistical import (
    StatisticalModel,
    StatisticalGrammar,
    ResidualError,
    RandomEffect,
    DEFAULT_STATISTICAL_GRAMMAR,
)

__all__ = [
    "PMGDerivation",
    "Component",
    "weighted_choice",
    "StructuralModel",
    "StructuralGrammar",
    "DEFAULT_STRUCTURAL_GRAMMAR",
    "CovariateModel",
    "CovariateGrammar",
    "CovariateEffect",
    "DEFAULT_COVARIATE_GRAMMAR",
    "StatisticalModel",
    "StatisticalGrammar",
    "ResidualError",
    "RandomEffect",
    "DEFAULT_STATISTICAL_GRAMMAR",
]
