"""evaluate.py — run AMI v4 on one or more benchmarks and print a results table.

Usage:
  python -m ami_v4.evaluate                                 # all benchmarks
  python -m ami_v4.evaluate --benchmark plankton            # single benchmark
  python -m ami_v4.evaluate --config ami_v4/config/v4.yaml  # override config
  python -m ami_v4.evaluate --no-llm --no-evidence --no-residual-theorist
                                                            # ablation run
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import pathlib
import sys
import time
from typing import Dict, List, Optional

# Make this script runnable both as a module and as a standalone script.
_THIS = pathlib.Path(__file__).resolve()
_ROOT = _THIS.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ami_v4.main import AMIV4Config, run_ami_v4
from ami_v4.benchmarks import get_benchmark
from ami_v4.utils.logging_utils import get_logger


logger = get_logger("ami_v4.evaluate")


BENCHMARKS_ORDER = ["lung_cancer", "chemo_radio", "warfarin", "plankton",
                    "phenytoin", "vancomycin"]


def _load_config(path: Optional[str], overrides: Dict) -> AMIV4Config:
    if path and os.path.exists(path):
        cfg = AMIV4Config.from_yaml(path)
    else:
        cfg = AMIV4Config()
    for k, v in overrides.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


def _fmt_mse(x: float) -> str:
    if not math.isfinite(x):
        return "inf"
    if x < 1e-2:
        return f"{x:.3e}"
    return f"{x:.4g}"


def _emit_table(rows: List[Dict]) -> str:
    cols = ["Benchmark", "AMI v4 MSE", "D3-hybrid MSE", "Zero-rate MSE",
            "Mechanism Recovered", "Experiments Used"]
    lines = [" | ".join(cols), " | ".join(["---"] * len(cols))]
    for r in rows:
        lines.append(" | ".join([
            r["name"],
            _fmt_mse(r["ami_v4_mse"]),
            _fmt_mse(r["d3_hybrid_mse"]),
            _fmt_mse(r["zero_rate_mse"]),
            "yes" if r["mechanism_recovered"] else "no",
            str(r["experiments_used"]),
        ]))
    return "\n".join(lines)


def run_single(name: str, cfg: AMIV4Config) -> Dict:
    benchmark = get_benchmark(name)
    t0 = time.time()
    state, result = run_ami_v4(benchmark, cfg=cfg)
    dt = time.time() - t0
    out = {
        "name": benchmark.name,
        "ami_v4_mse": result.mse_final,
        "d3_hybrid_mse": benchmark.d3_hybrid_mse,
        "zero_rate_mse": benchmark.zero_rate_mse,
        "mechanism_recovered": result.mechanism_recovered,
        "experiments_used": result.experiments_used,
        "map_signature": result.notes.get("map_signature", ""),
        "round_log": state.round_log,
        "runtime_s": dt,
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="ami_v4/config/v4.yaml")
    ap.add_argument("--benchmark", type=str, default="all")
    ap.add_argument("--out", type=str, default="ami_v4/logs/results.json")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--no-evidence", action="store_true")
    ap.add_argument("--no-residual-theorist", action="store_true")
    ap.add_argument("--no-falsifier", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--n-rounds", type=int, default=None)
    args = ap.parse_args()

    overrides = {}
    if args.no_llm: overrides["use_llm"] = False
    if args.no_evidence: overrides["use_evidence"] = False
    if args.no_residual_theorist: overrides["use_residual_theorist"] = False
    if args.no_falsifier: overrides["use_falsifier"] = False
    if args.seed is not None: overrides["seed"] = args.seed
    if args.n_rounds is not None: overrides["n_rounds"] = args.n_rounds

    cfg = _load_config(args.config, overrides)

    if args.benchmark == "all":
        names = BENCHMARKS_ORDER
    else:
        names = [args.benchmark]

    rows: List[Dict] = []
    for name in names:
        logger.info("=== Benchmark: %s ===", name)
        try:
            r = run_single(name, cfg)
        except Exception as e:
            logger.error("Benchmark %s failed: %s", name, e, exc_info=True)
            continue
        rows.append(r)
        logger.info("Benchmark %s finished: MSE=%.4g recovered=%s "
                    "(runtime %.1fs)",
                    name, r["ami_v4_mse"], r["mechanism_recovered"],
                    r["runtime_s"])

    print("\n" + _emit_table(rows))

    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"config": cfg.__dict__, "rows": rows}, f, indent=2,
                      default=str)
        logger.info("Wrote %s", args.out)


if __name__ == "__main__":
    main()
