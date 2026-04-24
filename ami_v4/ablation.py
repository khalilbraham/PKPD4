"""Ablation runner — quantify the contribution of each v4 module.

Directly addresses the D3 reviewer's complaint:
  'There is no ablation study on model design or case study on different
   module choice, which makes it hard to evaluate the robustness of the
   proposed framework.'

Produces a matrix of (benchmark, configuration) -> MSE. Configurations:

  full            all three new modules enabled (LLM + Evidence + Residual Theorist)
  no_evidence     LLM + Residual Theorist, PubMed/S2 disabled
  no_theorist     LLM + Evidence, but Residual Theorist disabled
  no_llm          LLM off (heuristic residual theorist only)
  v3_like         everything off — pure grammar + ODE + EIG (approximates v3)

Run with:
  python -m ami_v4.ablation --benchmarks plankton lung_cancer
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
import time
from typing import Dict, List

_THIS = pathlib.Path(__file__).resolve()
_ROOT = _THIS.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ami_v4.main import AMIV4Config, run_ami_v4
from ami_v4.benchmarks import get_benchmark
from ami_v4.utils.logging_utils import get_logger


logger = get_logger("ami_v4.ablation")


ABLATION_CONFIGS: Dict[str, Dict] = {
    "full":          dict(use_llm=True,  use_evidence=True,  use_residual_theorist=True,  use_falsifier=True),
    "no_evidence":   dict(use_llm=True,  use_evidence=False, use_residual_theorist=True,  use_falsifier=True),
    "no_theorist":   dict(use_llm=True,  use_evidence=True,  use_residual_theorist=False, use_falsifier=True),
    "no_llm":        dict(use_llm=False, use_evidence=False, use_residual_theorist=True,  use_falsifier=True),
    "v3_like":       dict(use_llm=False, use_evidence=False, use_residual_theorist=False, use_falsifier=False),
}


def run_ablation(benchmarks: List[str], n_rounds: int = 2,
                 seed_particles: int = 4,
                 ) -> Dict[str, Dict[str, Dict]]:
    results: Dict[str, Dict[str, Dict]] = {}
    for b_name in benchmarks:
        results[b_name] = {}
        for cfg_name, overrides in ABLATION_CONFIGS.items():
            cfg = AMIV4Config(seed=0, n_rounds=n_rounds,
                              seed_particles=seed_particles,
                              **overrides)
            t0 = time.time()
            try:
                state, result = run_ami_v4(get_benchmark(b_name), cfg=cfg)
                row = {
                    "mse": result.mse_final,
                    "mechanism_recovered": result.mechanism_recovered,
                    "experiments_used": result.experiments_used,
                    "map_signature": result.notes.get("map_signature", ""),
                    "runtime_s": time.time() - t0,
                }
            except Exception as e:
                logger.error("%s/%s failed: %s", b_name, cfg_name, e)
                row = {"mse": float("nan"), "mechanism_recovered": False,
                       "experiments_used": 0, "runtime_s": time.time() - t0,
                       "error": str(e)}
            results[b_name][cfg_name] = row
            logger.info("%s / %s  -> MSE %.4g  recovered=%s  %.1fs",
                        b_name, cfg_name, row.get("mse"),
                        row.get("mechanism_recovered"),
                        row.get("runtime_s"))
    return results


def format_markdown_matrix(results: Dict) -> str:
    benchmarks = list(results.keys())
    cfg_order = list(ABLATION_CONFIGS.keys())
    header = ["ablation"] + benchmarks
    lines = [" | ".join(header), " | ".join(["---"] * len(header))]
    for cfg_name in cfg_order:
        row = [cfg_name]
        for b in benchmarks:
            cell = results[b].get(cfg_name, {})
            mse = cell.get("mse", float("nan"))
            rec = "✓" if cell.get("mechanism_recovered") else "✗"
            row.append(f"{mse:.3g} ({rec})")
        lines.append(" | ".join(row))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmarks", nargs="+", default=["plankton"])
    ap.add_argument("--n-rounds", type=int, default=2)
    ap.add_argument("--seed-particles", type=int, default=4)
    ap.add_argument("--out", type=str, default="ami_v4/logs/ablation.json")
    args = ap.parse_args()

    results = run_ablation(args.benchmarks,
                           n_rounds=args.n_rounds,
                           seed_particles=args.seed_particles)
    print("\n## Ablation matrix — MSE (mechanism recovered)\n")
    print(format_markdown_matrix(results))

    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Wrote %s", args.out)


if __name__ == "__main__":
    main()
