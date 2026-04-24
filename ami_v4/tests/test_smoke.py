"""Smoke tests. Each keeps runtime below ~60s and works without a live LLM."""
from __future__ import annotations

import sys
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np


def test_grammar_roundtrip():
    from ami_v4.grammar import (
        DEFAULT_STRUCTURAL_GRAMMAR, DEFAULT_COVARIATE_GRAMMAR, DEFAULT_STATISTICAL_GRAMMAR,
    )
    rng = np.random.default_rng(0)
    s = DEFAULT_STRUCTURAL_GRAMMAR.sample(rng)
    c = DEFAULT_COVARIATE_GRAMMAR.sample(rng)
    e = DEFAULT_STATISTICAL_GRAMMAR.sample(rng)
    assert s.name in DEFAULT_STRUCTURAL_GRAMMAR.log_weights
    assert c.name in DEFAULT_COVARIATE_GRAMMAR.log_weights
    assert e.name in DEFAULT_STATISTICAL_GRAMMAR.log_weights


def test_equilibrium_fit_matches_noise_floor():
    from ami_v4.benchmarks import get_benchmark
    from ami_v4.grammar import DEFAULT_COVARIATE_GRAMMAR, DEFAULT_STATISTICAL_GRAMMAR
    from ami_v4.grammar.structural import get_structural_model
    from ami_v4.models.population_model import PopulationModel
    from ami_v4.models.likelihood import fit_population_map

    rng = np.random.default_rng(0)
    b = get_benchmark("plankton")
    ds = b.initial_dataset(rng)
    m = PopulationModel(
        structural=get_structural_model("equilibrium"),
        covariate=DEFAULT_COVARIATE_GRAMMAR.by_name("empty"),
        statistical=DEFAULT_STATISTICAL_GRAMMAR.by_name("additive_no_bsv"),
    )
    fit = fit_population_map(m, ds, epochs=200, n_restarts=2)
    # Should be within 2x of zero-rate baseline ~ 8.2e-7.
    assert fit.mse < 5e-6, f"Expected MSE < 5e-6, got {fit.mse}"


def test_residual_theorist_null_verdict_from_flat_residuals():
    from ami_v4.agents.residual_theorist import _heuristic_verdict, _residual_stats
    residuals = [np.random.normal(0, 1e-3, size=20) for _ in range(6)]
    stats = _residual_stats(residuals)
    v = _heuristic_verdict(stats)
    assert v.verdict == "null_mechanism"


def test_latent_force_parser():
    from ami_v4.models.latent_force import (
        parse_latent_force, SinusoidalForce, ExponentialDecayForce, NullForce,
    )
    assert isinstance(parse_latent_force("A*sin(2*pi*t/24 + phi)", "CL"),
                      SinusoidalForce)
    assert isinstance(parse_latent_force("A*exp(-k*t)", "CL"),
                      ExponentialDecayForce)
    assert isinstance(parse_latent_force("", "CL"), NullForce)


def test_evidence_retriever_degrades_gracefully_when_disabled():
    from ami_v4.agents.evidence_retriever import EvidenceRetriever
    r = EvidenceRetriever(pubmed_email="", enabled=False)
    cits = r.query(mechanism="warfarin", drug="warfarin")
    assert cits == []
    score, cits = r.ground_prior("CYP2C9_CL", drug="warfarin")
    assert score == 0.0


if __name__ == "__main__":
    import traceback
    tests = [fn for name, fn in globals().items() if name.startswith("test_")]
    passed = 0
    failed = 0
    for fn in tests:
        try:
            fn()
            passed += 1
            print(f"[PASS] {fn.__name__}")
        except Exception as e:
            failed += 1
            print(f"[FAIL] {fn.__name__}: {e}")
            traceback.print_exc()
    print(f"\n{passed}/{passed+failed} tests passed.")
    sys.exit(0 if failed == 0 else 1)
