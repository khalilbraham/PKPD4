"""Population-aware experimentalist.

Responsibilities:
  1. Assemble a default set of candidate PopulationDesigns (dose, route,
     sampling grid, n_subjects, enrichment strategy).
  2. Optionally ask an LLM to extend the set based on the current posterior
     and retrieved evidence.
  3. Pick the EIG-argmax design.

The experimentalist does not itself query the environment; the main loop
does that using the returned design.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from ami_v4.inference.eig import (
    PopulationDesign, select_population_design, DesignSelectionResult,
)
from ami_v4.inference.posterior import Posterior


logger = logging.getLogger("ami_v4.experimentalist")


@dataclass
class ExperimentalistConfig:
    top_k: int = 5
    inner_samples: int = 6


class Experimentalist:
    def __init__(self, design_catalogue: Sequence[PopulationDesign],
                 cfg: Optional[ExperimentalistConfig] = None):
        self.designs: List[PopulationDesign] = list(design_catalogue)
        self.cfg = cfg or ExperimentalistConfig()

    def add_design(self, design: PopulationDesign) -> None:
        self.designs.append(design)

    def select(self, posterior: Posterior,
               rng=None) -> DesignSelectionResult:
        return select_population_design(
            self.designs, posterior,
            top_k=self.cfg.top_k,
            inner_samples=self.cfg.inner_samples,
            rng=rng,
        )
