"""Virtual-patient sampler for a PopulationDesign.

Given a design — dose/route/sampling grid/n_subjects/enrichment — build a
Dataset of synthesised subjects with covariates drawn from the strategy's
population (e.g., ``renal_impaired`` => CRCL in [15, 50]).

Observations (``y``) are left as zeros; the benchmark's ``simulate`` method
fills them in by integrating the true model and adding noise. The sampler
is also used by EIG / falsifier to generate hypothetical designs without
touching the real environment.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from ami_v4.models.population_model import Dataset, Subject
from ami_v4.inference.eig import PopulationDesign


ENRICHMENT_PROFILES: Dict[str, Dict[str, Tuple[float, float, str]]] = {
    "random": {
        "WT": (50.0, 100.0, "uniform"),
        "CYP2C9": (0.0, 2.0, "choice"),
        "CRCL": (60.0, 130.0, "uniform"),
    },
    "renal_impaired": {
        "WT": (55.0, 95.0, "uniform"),
        "CYP2C9": (0.0, 2.0, "choice"),
        "CRCL": (15.0, 50.0, "uniform"),
    },
    "poor_metabolizer": {
        "WT": (55.0, 95.0, "uniform"),
        "CYP2C9": (2.0, 2.0, "choice"),        # homozygous variant
        "CRCL": (60.0, 130.0, "uniform"),
    },
    "heavy_weight": {
        "WT": (95.0, 135.0, "uniform"),
        "CYP2C9": (0.0, 1.0, "choice"),
        "CRCL": (60.0, 120.0, "uniform"),
    },
    "pediatric": {
        "WT": (20.0, 40.0, "uniform"),
        "CYP2C9": (0.0, 2.0, "choice"),
        "CRCL": (60.0, 130.0, "uniform"),
    },
}


def _draw(kind: str, lo: float, hi: float, rng: np.random.Generator) -> float:
    if kind == "uniform":
        return float(rng.uniform(lo, hi))
    if kind == "choice":
        values = list(range(int(round(lo)), int(round(hi)) + 1))
        if not values:
            return float(lo)
        return float(rng.choice(values))
    raise ValueError(f"Unknown enrichment kind {kind}")


def synthesize_subjects(design: PopulationDesign,
                        rng: np.random.Generator,
                        covariate_keys=None) -> Dataset:
    """Build a Dataset for a design — covariates set, y left zero."""
    profile = ENRICHMENT_PROFILES.get(design.enrichment,
                                      ENRICHMENT_PROFILES["random"])
    # Apply explicit overrides.
    profile = {k: (design.covariate_overrides[k][0],
                   design.covariate_overrides[k][1],
                   profile[k][2] if k in profile else "uniform")
               for k in profile} \
              if not design.covariate_overrides \
              else {k: (design.covariate_overrides.get(k, (profile[k][0], profile[k][1]))[0],
                        design.covariate_overrides.get(k, (profile[k][0], profile[k][1]))[1],
                        profile[k][2] if k in profile else "uniform")
                    for k in profile}

    keys = tuple(covariate_keys) if covariate_keys is not None \
        else tuple(profile.keys())

    subjects = []
    t_eval = np.asarray(design.sampling_times, dtype=np.float32)
    for sid in range(design.n_subjects):
        cov = {k: _draw(profile[k][2], profile[k][0], profile[k][1], rng)
               for k in profile}
        doses = [(float(t_eval[0]), float(design.dose), design.route)]
        subjects.append(Subject(
            subject_id=sid, covariates=cov, doses=doses,
            t=t_eval.copy(),
            y=np.zeros_like(t_eval),
        ))
    return Dataset(subjects=subjects, covariate_keys=keys,
                   time_unit="hours")
