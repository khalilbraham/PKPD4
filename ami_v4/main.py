"""AMI v4 main loop.

Orchestrates:
  1. Grammar-prior grounding via EvidenceRetriever
  2. Initial PMG particle draw (structural x covariate x statistical)
  3. Posterior seeding: fit every particle on the initial dataset
  4. Iterative rounds:
        a) LLM Proposer — PMG reweight + new candidates
        b) Refit every particle on accumulated data
        c) Residual Theorist — diagnose MAP residuals, mutate model (null /
           latent force / misspecification)
        d) Experimentalist — select EIG-optimal design and query environment
        e) Falsifier — enrichment-space disagreement + safety check
        f) Log diagnostics, check convergence
  5. Evaluate on held-out test dataset; return BenchmarkResult.

The main loop is self-contained (no CLI glue) and is invoked by
``evaluate.py`` per benchmark.
"""
from __future__ import annotations

import logging
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ami_v4.grammar import (
    DEFAULT_STRUCTURAL_GRAMMAR, DEFAULT_COVARIATE_GRAMMAR, DEFAULT_STATISTICAL_GRAMMAR,
    StructuralGrammar, CovariateGrammar, StatisticalGrammar,
    StructuralModel, CovariateModel, StatisticalModel,
)
from ami_v4.grammar.structural import get_structural_model, EquilibriumModel
from ami_v4.grammar.covariate import CovariateModel as CovModel
from ami_v4.models.population_model import PopulationModel, Dataset
from ami_v4.models.latent_force import NullForce
from ami_v4.models.likelihood import fit_population_map
from ami_v4.inference.posterior import Posterior, PopulationHypothesis
from ami_v4.inference.eig import select_population_design, PopulationDesign
from ami_v4.agents.evidence_retriever import EvidenceRetriever
from ami_v4.agents.residual_theorist import ResidualTheorist
from ami_v4.agents.experimentalist import Experimentalist, ExperimentalistConfig
from ami_v4.agents.falsifier import EnrichmentFalsifier, FalsificationResult
from ami_v4.agents.hallucination_guard import validate_llm_candidate
from ami_v4.agents.seeding_agent import PKPDSeedingAgent
from ami_v4.benchmarks.base import Benchmark, BenchmarkResult
from ami_v4.utils.llm_client import call_llm_json
from ami_v4.utils.logging_utils import get_logger, set_global_seed
from ami_v4.utils.prompts import SYSTEM_PROPOSER, USER_PROPOSER


logger = get_logger("ami_v4.main")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class AMIV4Config:
    seed: int = 0
    n_rounds: int = 6
    seed_particles: int = 8
    llm_max_candidates: int = 4
    use_llm: bool = True
    use_evidence: bool = True
    use_residual_theorist: bool = True
    use_falsifier: bool = True
    llm_model: str = "claude-sonnet-4-6"

    fit_lr: float = 0.05
    fit_epochs: int = 200
    fit_patience: int = 30
    n_restarts: int = 1

    eig_top_k: int = 5
    eig_inner_samples: int = 6
    falsifier_top_k: int = 4
    falsifier_log_penalty: float = -2.0
    falsifier_safety_threshold: float = 2.0

    min_weight: float = 1e-3
    beta_llm: float = 1.0
    lambda_complexity: float = 0.5
    kappa_evidence_mismatch: float = 1.0
    max_dataset_subjects: int = 120
    max_posterior_size: int = 8

    pubmed_email: str = "khalilbrahem.kb@gmail.com"

    @classmethod
    def from_yaml(cls, path: str) -> "AMIV4Config":
        try:
            import yaml
        except ImportError:
            return cls()
        with open(path) as f:
            raw = yaml.safe_load(f)
        out = cls()
        run = raw.get("run", {})
        inf = raw.get("inference", {})
        eig = raw.get("eig", {})
        fal = raw.get("falsifier", {})
        post = raw.get("posterior", {})
        ret = raw.get("retrieval", {})
        for k, v in run.items():
            if hasattr(out, k):
                setattr(out, k, v)
        for k, v in inf.items():
            if hasattr(out, k):
                setattr(out, k, v)
        if "top_k" in eig: out.eig_top_k = eig["top_k"]
        if "inner_samples" in eig: out.eig_inner_samples = eig["inner_samples"]
        if "top_k" in fal: out.falsifier_top_k = fal["top_k"]
        if "log_penalty_on_fail" in fal: out.falsifier_log_penalty = fal["log_penalty_on_fail"]
        if "safety_threshold" in fal: out.falsifier_safety_threshold = fal["safety_threshold"]
        for k, v in post.items():
            if hasattr(out, k.replace(".", "_")):
                setattr(out, k.replace(".", "_"), v)
        if "pubmed_email" in ret: out.pubmed_email = ret["pubmed_email"]
        return out


# ---------------------------------------------------------------------------
# Grammar assembly
# ---------------------------------------------------------------------------

def _make_seed_models(sg: StructuralGrammar,
                      cg: CovariateGrammar,
                      eg: StatisticalGrammar,
                      max_total: int = 12) -> List[PopulationModel]:
    """One fixed, benchmark-agnostic seed set covering all structural forms.

    Every structural skeleton appears exactly once, paired with empty
    covariates and the simplest compatible statistical model.  No benchmark
    name is used so the seeds never encode the ground truth.  The LLM
    proposer and active learning loop are responsible for discovering the
    right covariate structure and statistical model from data.
    """
    def mk(s_name, c_name, e_name):
        return PopulationModel(
            structural=get_structural_model(s_name),
            covariate=cg.by_name(c_name),
            statistical=eg.by_name(e_name),
        )

    # saturable_elimination is intentionally excluded — it is the OOD target for
    # the phenytoin benchmark and must be discovered from data, not seeded.
    models = [
        mk("equilibrium",           "empty", "additive_no_bsv"),
        mk("one_compartment",       "empty", "prop_no_bsv"),
        mk("two_compartment",       "empty", "prop_no_bsv"),
        mk("indirect_response",     "empty", "additive_no_bsv"),
        mk("tumor_chemo",           "empty", "additive_no_bsv"),
        mk("tumor_chemo_radio",     "empty", "additive_no_bsv"),
    ]
    return models[:max_total]


# ---------------------------------------------------------------------------
# Grammar prior (beta * s_LLM - lambda * complexity)
# ---------------------------------------------------------------------------

def _grammar_log_prior(model: PopulationModel,
                       cfg: AMIV4Config,
                       structural_grammar: StructuralGrammar,
                       covariate_grammar: CovariateGrammar,
                       statistical_grammar: StatisticalGrammar,
                       evidence_support: float = 0.0,
                       ) -> float:
    lp_s = structural_grammar.log_prob(model.structural)
    lp_c = covariate_grammar.log_prob(model.covariate)
    lp_e = statistical_grammar.log_prob(model.statistical)
    base = lp_s + lp_c + lp_e
    penalty = cfg.lambda_complexity * model.complexity()
    grounding = cfg.kappa_evidence_mismatch * evidence_support
    return base - penalty + grounding


# ---------------------------------------------------------------------------
# Fit & score one hypothesis
# ---------------------------------------------------------------------------

def _fit_hypothesis(model: PopulationModel, dataset: Dataset,
                    cfg: AMIV4Config,
                    structural_grammar: StructuralGrammar,
                    covariate_grammar: CovariateGrammar,
                    statistical_grammar: StatisticalGrammar,
                    evidence_support: float = 0.0,
                    source: str = "grammar",
                    extra_log_prior: float = 0.0,
                    warm_start_theta: Optional[Dict] = None,
                    ) -> PopulationHypothesis:
    try:
        rng_seed = (hash(model.signature()) ^ cfg.seed) & 0x7FFFFFFF
        # Warm-start: 1 restart + 1/3 epochs is enough when starting near
        # the previous solution; the dataset only grew by one experiment.
        epochs    = max(cfg.fit_epochs // 3, 60) if warm_start_theta else cfg.fit_epochs
        restarts  = 1                              if warm_start_theta else cfg.n_restarts
        fit = fit_population_map(
            model, dataset,
            initial_theta=warm_start_theta,
            lr=cfg.fit_lr, epochs=epochs,
            patience=cfg.fit_patience, n_restarts=restarts,
            rng_seed=rng_seed,
        )
    except Exception as e:
        logger.warning("Fit failed for %s: %s", model.signature(), e)
        return PopulationHypothesis(
            model=model, log_prior=-math.inf, log_evidence=-math.inf,
            nll=math.inf, mse=math.inf, n_data=0,
            source=source, fitted=False,
        )

    # Guard against nan nll (can occur when the ODE diverges on a bad
    # parameter combination) — treat as an uninformative fit.
    log_evidence = fit.log_evidence_bic
    if not math.isfinite(log_evidence):
        log_evidence = -math.inf
    nll = fit.nll if math.isfinite(fit.nll) else math.inf
    mse = fit.mse if math.isfinite(fit.mse) else math.inf

    log_prior = _grammar_log_prior(model, cfg, structural_grammar,
                                   covariate_grammar, statistical_grammar,
                                   evidence_support=evidence_support)
    return PopulationHypothesis(
        model=model,
        log_prior=log_prior,
        log_evidence=log_evidence,
        extra_log_prior=extra_log_prior,
        nll=nll,
        mse=mse,
        n_data=fit.n_data,
        source=source,
        fitted=True,
        residuals=fit.residuals,
        fit_theta_pop=fit.theta_pop,
        fit_extra=fit.extra_params,
        fit_phi=fit.phi,
    )


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

@dataclass
class AMIV4State:
    benchmark: Benchmark
    posterior: Posterior
    dataset: Dataset
    structural_grammar: StructuralGrammar
    covariate_grammar: CovariateGrammar
    statistical_grammar: StatisticalGrammar
    round: int = 0
    experiments_used: int = 0
    round_log: List[Dict[str, Any]] = field(default_factory=list)


def run_ami_v4(benchmark: Benchmark, cfg: Optional[AMIV4Config] = None
               ) -> Tuple[AMIV4State, BenchmarkResult]:
    cfg = cfg or AMIV4Config()
    set_global_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    # ----- grammar -----
    sg = DEFAULT_STRUCTURAL_GRAMMAR
    cg = DEFAULT_COVARIATE_GRAMMAR
    eg = DEFAULT_STATISTICAL_GRAMMAR

    # ----- evidence retriever -----
    retriever = EvidenceRetriever(
        pubmed_email=cfg.pubmed_email,
        enabled=cfg.use_evidence,
    )
    theorist = ResidualTheorist(retriever=retriever,
                                model=cfg.llm_model,
                                use_llm=cfg.use_llm and cfg.use_residual_theorist)

    # ----- initial dataset -----
    dataset = benchmark.initial_dataset(rng)
    experiments_used = 1

    # ----- seed particles via PKPD specialist agent -----
    seeding_agent = PKPDSeedingAgent(
        model=cfg.llm_model,
        retriever=retriever,
        use_llm=cfg.use_llm,
    )
    seed_proposals = seeding_agent.propose(
        drug_name=benchmark.drug_name,
        disease=benchmark.disease,
        dataset=dataset,
        sg=sg, cg=cg, eg=eg,
        max_seeds=cfg.seed_particles,
    )
    posterior = Posterior(min_weight=cfg.min_weight)
    for model, rationale in seed_proposals:
        if rationale:
            logger.info("Seed: %s — %s", model.signature(), rationale)
        h = _fit_hypothesis(model, dataset, cfg, sg, cg, eg, source="seed")
        posterior.add(h)

    logger.info("After seeding:\n%s", posterior.report(top_k=4))

    # ----- design catalogue -----
    design_catalogue = benchmark.design_catalogue()
    experimentalist = Experimentalist(
        design_catalogue,
        cfg=ExperimentalistConfig(top_k=cfg.eig_top_k,
                                  inner_samples=cfg.eig_inner_samples),
    )
    falsifier = (EnrichmentFalsifier(
        design_catalogue, retriever=retriever,
        drug_name=benchmark.drug_name,
        safety_threshold=cfg.falsifier_safety_threshold,
        top_k=cfg.falsifier_top_k,
    ) if cfg.use_falsifier else None)

    state = AMIV4State(benchmark=benchmark, posterior=posterior,
                       dataset=dataset,
                       structural_grammar=sg,
                       covariate_grammar=cg,
                       statistical_grammar=eg,
                       experiments_used=experiments_used)

    # --------------------------------------------------------------
    # Iteration
    # --------------------------------------------------------------
    for round_idx in range(cfg.n_rounds):
        t0 = time.time()
        state.round = round_idx + 1
        round_log: Dict[str, Any] = {"round": state.round}

        # --- LLM proposer (grammar-level) ---
        if cfg.use_llm:
            new_cands = _call_llm_proposer(
                state, cfg, retriever,
                benchmark_description=benchmark.description,
            )
            for m in new_cands:
                h = _fit_hypothesis(m, state.dataset, cfg,
                                    state.structural_grammar,
                                    state.covariate_grammar,
                                    state.statistical_grammar,
                                    source="llm")
                state.posterior.add(h)

        # --- Update grammar-prior weights (no refit needed) ---
        # The LLM may have reweighted the grammar above; reflect that in
        # posterior weights immediately without the cost of a full rescore.
        state.posterior.reweight_priors(lambda m: _grammar_log_prior(
            m, cfg, state.structural_grammar,
            state.covariate_grammar, state.statistical_grammar,
        ))
        state.posterior.prune(max_size=cfg.max_posterior_size)

        # --- Residual Theorist on MAP atom ---
        if cfg.use_residual_theorist:
            best = state.posterior.map()
            if best is not None and best.fitted and best.residuals is not None:
                verdict = theorist.diagnose(
                    best.model, best.residuals,
                    dataset=state.dataset,
                    drug=benchmark.drug_name,
                    disease=benchmark.disease,
                )
                round_log["theorist_verdict"] = verdict.verdict
                round_log["theorist_confidence"] = verdict.confidence
                # Full rationale is preserved to surface LLM reasoning for
                # review / auditability (addresses the transparency critique).
                round_log["theorist_argument"] = verdict.argument
                round_log["theorist_used_fallback"] = verdict.used_fallback
                round_log["theorist_citations"] = [
                    c.short() for c in verdict.citations
                ]
                # Act on the verdict.
                if verdict.verdict == "null_mechanism":
                    # Elevate the equilibrium particle's prior.
                    eq_sig = "S:equilibrium|C:empty|E:additive_no_bsv|F:no_force"
                    atom = state.posterior.get(eq_sig)
                    if atom is not None:
                        atom.extra_log_prior += 1.5
                elif verdict.verdict == "latent_force":
                    force = verdict.as_latent_force()
                    if force is not None:
                        augmented = best.model.copy_with(latent_force=force)
                        h = _fit_hypothesis(
                            augmented, state.dataset, cfg,
                            state.structural_grammar, state.covariate_grammar,
                            state.statistical_grammar, source="theorist",
                        )
                        state.posterior.add(h)
                elif verdict.verdict == "misspecification":
                    # Expand grammar by adding the suggested covariate template.
                    if verdict.covariate_to_add == "CYP2C9":
                        for template in ("WT_CL_CYP", "WT_CL_CYP_V"):
                            cov = state.covariate_grammar.by_name(template)
                            new_model = best.model.copy_with(covariate=cov)
                            h = _fit_hypothesis(
                                new_model, state.dataset, cfg,
                                state.structural_grammar,
                                state.covariate_grammar,
                                state.statistical_grammar, source="theorist",
                            )
                            state.posterior.add(h)
                    # When the theorist suggests saturable/MM kinetics, inject
                    # saturable_elimination candidates directly so discovery
                    # doesn't rely solely on the LLM proposer finding it.
                    rule = (verdict.suggested_grammar_rule or "").lower()
                    if any(kw in rule for kw in
                           ("saturable", "mm", "michaelis", "nonlinear",
                            "vmax", "km", "saturation")):
                        sat_struct = get_structural_model("saturable_elimination")
                        for cov_name in ("empty", "WT_CL"):
                            try:
                                cov = state.covariate_grammar.by_name(cov_name)
                            except Exception:
                                continue
                            new_model = PopulationModel(
                                structural=sat_struct,
                                covariate=cov,
                                statistical=best.model.statistical,
                            )
                            if new_model.signature() not in state.posterior:
                                h = _fit_hypothesis(
                                    new_model, state.dataset, cfg,
                                    state.structural_grammar,
                                    state.covariate_grammar,
                                    state.statistical_grammar,
                                    source="theorist",
                                    # Bonus to compensate the extra-param BIC
                                    # penalty so MM competes on equal footing.
                                    extra_log_prior=2.0,
                                )
                                state.posterior.add(h)

        # --- Experimentalist: pick EIG-optimal design and query env ---
        try:
            selection = experimentalist.select(state.posterior, rng=rng)
            round_log["selected_design"] = selection.design.name
            round_log["selected_eig"] = selection.eig
            new_subjects = benchmark.simulate(selection.design, rng)
            state.dataset.subjects.extend(new_subjects)
            state.experiments_used += 1
        except Exception as e:
            logger.warning("Experimentalist step failed: %s", e)

        # --- Falsifier ---
        if falsifier is not None:
            try:
                falsi = falsifier.pick(state.posterior, rng=rng)
                if falsi is not None and not falsi.blocked:
                    round_log["falsifier_design"] = falsi.design.name
                    round_log["falsifier_spread"] = falsi.spread
                    # Query the environment, append observations.
                    subs = benchmark.simulate(falsi.design, rng)
                    state.dataset.subjects.extend(subs)
                    state.experiments_used += 1
            except Exception as e:
                logger.warning("Falsifier step failed: %s", e)

        # --- Cap dataset to avoid O(N²) growth in fitting ---
        if len(state.dataset.subjects) > cfg.max_dataset_subjects:
            state.dataset.subjects = random.sample(
                state.dataset.subjects, cfg.max_dataset_subjects)
            logger.info("Dataset capped at %d subjects (was over limit).",
                        cfg.max_dataset_subjects)

        # --- Refit after data collection (warm-started from previous theta) ---
        state.posterior.rescore(lambda h: _fit_hypothesis(
            h.model, state.dataset, cfg,
            state.structural_grammar, state.covariate_grammar,
            state.statistical_grammar,
            source=h.source, extra_log_prior=h.extra_log_prior,
            warm_start_theta=h.fit_theta_pop if h.fitted else None,
        ))
        state.posterior.prune(max_size=cfg.max_posterior_size)

        round_log["map"] = state.posterior.map().key if state.posterior.map() else ""
        round_log["ess"] = state.posterior.effective_size()
        round_log["time_s"] = time.time() - t0
        state.round_log.append(round_log)
        logger.info("Round %d ended (ESS=%.2f, t=%.1fs):\n%s",
                    state.round, round_log["ess"], round_log["time_s"],
                    state.posterior.report(top_k=3))

    result = benchmark.evaluate(state.posterior, state.experiments_used)
    return state, result


# ---------------------------------------------------------------------------
# LLM proposer glue
# ---------------------------------------------------------------------------

def _call_llm_proposer(state: AMIV4State, cfg: AMIV4Config,
                       retriever: Optional[EvidenceRetriever],
                       benchmark_description: str = "") -> List[PopulationModel]:
    """Ask the LLM for PMG reweights + new candidates. Safe on no-LLM."""
    top = state.posterior.top_k(cfg.eig_top_k)
    top_repr = "\n".join(
        f"- w={w:.3f} sig={h.key} mse={h.mse:.3g}"
        for h, w in top
    )
    evidence = ""
    if retriever is not None and cfg.use_evidence:
        cits = retriever.query(mechanism="PK population model",
                               drug=state.benchmark.drug_name,
                               disease=state.benchmark.disease,
                               max_results=3)
        evidence = retriever.format_for_prompt(cits)

    user = USER_PROPOSER.format(
        system_description=benchmark_description,
        retrieved_evidence=evidence or "(retrieval disabled)",
        top_hypotheses=top_repr or "(none)",
        max_candidates=cfg.llm_max_candidates,
    )
    result = call_llm_json(SYSTEM_PROPOSER, user, model=cfg.llm_model)
    if result.used_fallback or not result.data:
        return []

    data = result.data
    # Apply grammar reweights.
    try:
        s_d = data.get("structural_deltas", {}) or {}
        c_d = data.get("covariate_deltas", {}) or {}
        e_d = data.get("statistical_deltas", {}) or {}
        state.structural_grammar = state.structural_grammar.reweight(
            {k: float(v) for k, v in s_d.items()})
        state.covariate_grammar = state.covariate_grammar.reweight(
            {k: float(v) for k, v in c_d.items()})
        state.statistical_grammar = state.statistical_grammar.reweight(
            {k: float(v) for k, v in e_d.items()})
    except Exception as e:
        logger.warning("Grammar reweight parse failed: %s", e)

    out: List[PopulationModel] = []
    for c in data.get("candidates", []) or []:
        try:
            report = validate_llm_candidate(
                c, state.structural_grammar, state.covariate_grammar,
                state.statistical_grammar, retriever=retriever,
                drug=state.benchmark.drug_name,
                disease=state.benchmark.disease,
            )
            if not report.accepted:
                logger.info("LLM candidate rejected by guard: %s",
                            "; ".join(report.reasons))
                continue
            out.append(PopulationModel(
                structural=get_structural_model(c["structural"]),
                covariate=state.covariate_grammar.by_name(c["covariate"]),
                statistical=state.statistical_grammar.by_name(c["statistical"]),
            ))
        except Exception as e:
            logger.debug("Skipping malformed proposer candidate: %s", e)
            continue
    return out
