"""Real-data adapter.

Addresses the D3 reviewer's critique:
  'It would be better if the authors could demonstrate the feasibility
   of this method using real complex high-dimensional datasets whose
   dynamic is really unknown.'

Loads a NONMEM-style CSV into an AMI v4 Dataset. The schema is:
  ID, TIME, AMT, DV, RATE, WT, CRCL, CYP2C9, ...

where
  ID      — subject identifier
  TIME    — time since study start
  AMT     — dose amount (0 if observation row)
  DV      — dependent variable (observation; nan if dose-only row)
  RATE    — infusion rate (0 for oral bolus)
  <cov>   — any other column is treated as a baseline covariate

The loader does not modify the benchmark framework; a ``RealDataBenchmark``
subclass wraps the dataset so the main loop treats it like any other
benchmark. Ground-truth mechanism is UNKNOWN, so ``_mechanism_recovered``
always returns False; predictive MSE is still computable on a held-out
subject split.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from ami_v4.benchmarks.base import Benchmark
from ami_v4.inference.eig import PopulationDesign
from ami_v4.models.population_model import Dataset, Subject


def load_nonmem_csv(path: str,
                    covariate_keys: Tuple[str, ...] = ("WT", "CRCL", "CYP2C9"),
                    test_fraction: float = 0.2,
                    seed: int = 0) -> Tuple[Dataset, Dataset]:
    """Load a NONMEM-ish CSV into (train, test) Datasets.

    The split is at the *subject* level so no subject appears in both.
    """
    per_subject_rows: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = str(row.get("ID", "")).strip()
            if not sid:
                continue
            per_subject_rows[sid].append({k: _maybe_float(v)
                                          for k, v in row.items()})

    rng = np.random.default_rng(seed)
    sids = sorted(per_subject_rows.keys())
    rng.shuffle(sids)
    n_test = max(1, int(round(len(sids) * test_fraction)))
    test_sids = set(sids[:n_test])
    train_sids = [s for s in sids if s not in test_sids]

    def _assemble(ids) -> Dataset:
        subjects = []
        for sid in ids:
            rows = per_subject_rows[sid]
            doses = [(float(r["TIME"]), float(r["AMT"]),
                      "iv" if float(r.get("RATE", 0.0) or 0.0) > 0 else "oral")
                     for r in rows
                     if r.get("AMT") is not None
                     and not math.isnan(r["AMT"])
                     and float(r["AMT"]) > 0]
            obs_rows = [r for r in rows
                        if r.get("DV") is not None
                        and not math.isnan(r["DV"])]
            obs_rows.sort(key=lambda r: r["TIME"])
            t = np.asarray([r["TIME"] for r in obs_rows], dtype=np.float32)
            y = np.asarray([r["DV"] for r in obs_rows], dtype=np.float32)
            cov = {}
            if obs_rows:
                for k in covariate_keys:
                    cov[k] = float(obs_rows[0].get(k, 0.0) or 0.0)
            subjects.append(Subject(
                subject_id=int(sid) if sid.isdigit() else hash(sid) % (1 << 30),
                covariates=cov,
                doses=doses if doses else [(0.0, 0.0, "oral")],
                t=t, y=y,
            ))
        return Dataset(subjects=subjects, covariate_keys=covariate_keys,
                       time_unit="hours")

    return _assemble(train_sids), _assemble(list(test_sids))


def _maybe_float(v):
    if v is None or v == "":
        return float("nan")
    try:
        return float(v)
    except Exception:
        return v


class RealDataBenchmark(Benchmark):
    """Adapter that wraps a loaded real-data Dataset as a Benchmark.

    No ``simulate`` implementation — the benchmark is passive. The design
    catalogue is limited to the single "observational" design derived
    from the training set's sampling times.
    """
    name = "real_data"
    description = ("Real-data population PK dataset loaded from a "
                   "NONMEM-style CSV. Ground-truth mechanism is unknown; "
                   "predictive MSE is computed on a held-out subject split.")
    drug_name = ""
    disease = ""
    d3_hybrid_mse = float("nan")
    zero_rate_mse = float("nan")
    true_signature = ""

    def __init__(self, train: Dataset, test: Dataset):
        self._train = train
        self._held_out_dataset = test

    def initial_dataset(self, rng) -> Dataset:
        return self._train

    def design_catalogue(self) -> List[PopulationDesign]:
        if not self._train.subjects:
            return []
        t = self._train.subjects[0].t.tolist()
        return [PopulationDesign(
            name="observational", dose=0.0, route="oral",
            sampling_times=t, n_subjects=len(self._train.subjects),
            enrichment="random",
            description="Passive observational design (no interventions).",
        )]

    def simulate(self, design, rng):
        # Passive benchmark — cannot query new data. Return empty list; the
        # main loop will simply not grow the dataset in Experimentalist step.
        return []

    def _mechanism_recovered(self, hypothesis) -> bool:
        return False
