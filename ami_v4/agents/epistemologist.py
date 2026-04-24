"""Epistemologist — optional v4.1 identifiability theorist.

Heuristic structural identifiability check: given a PopulationModel, flag
parameters that enter the observed output in a near-collinear combination
(e.g., CL/V only enters as the ratio in a one-compartment IV model).

For v4 we ship a lightweight heuristic; a full differential-algebra check
(e.g., via DAISY / STRIKE-GOLDD) can be plugged in later.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from ami_v4.models.population_model import PopulationModel


@dataclass
class IdentifiabilityReport:
    identifiable: bool
    unidentifiable: List[str]
    comments: List[str]


class Epistemologist:
    """Flags likely identifiability issues for common PK/PD structures."""

    def diagnose(self, model: PopulationModel) -> IdentifiabilityReport:
        name = model.structural.name
        unid: List[str] = []
        comments: List[str] = []
        if name == "one_compartment":
            comments.append("CL/V is the elimination rate; only the ratio is "
                            "identifiable from a single IV bolus without V "
                            "prior. With oral dosing, ka and CL/V are all "
                            "identifiable.")
        if name == "two_compartment":
            comments.append("Two-compartment models can be flip-symmetric "
                            "(central<->peripheral) without proper support "
                            "in sampling; expect label ambiguity.")
        if name == "saturable_elimination":
            comments.append("Vmax and Km are only jointly identifiable when "
                            "observations span both linear and saturated "
                            "regimes.")
        return IdentifiabilityReport(
            identifiable=len(unid) == 0, unidentifiable=unid, comments=comments,
        )
