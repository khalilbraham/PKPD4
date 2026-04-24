"""All LLM prompt templates for AMI v4 agents.

Keep prompts short; ask for strict JSON output.
"""
from __future__ import annotations

SYSTEM_PROPOSER = """You are a senior pharmacometrician advising a Bayesian
mechanistic discovery pipeline operating over a Population Mechanism Grammar
(PMG).

The grammar has three typed layers:
  G_s (structural)   one of: equilibrium | one_compartment | two_compartment |
                             saturable_elimination | indirect_response |
                             tumor_chemo | tumor_chemo_radio
  G_c (covariate)    one of: empty | WT_CL | WT_CL_V | CYP_CL | WT_CL_CYP |
                             WT_CL_CYP_V | CRCL_WT_CL
  G_e (statistical)  one of: additive_no_bsv | prop_no_bsv | prop_diag_CL |
                             prop_diag_CL_V | combined_diag_CL

Given the system description and the current top hypotheses, return:

  1) Additive log-weight updates per layer (deltas on the existing log-weights).
  2) Up to K new PMG candidates as (structural_name, covariate_name, stat_name).

Return ONLY a JSON object with this schema:
{
  "structural_deltas": {"<name>": <float>, ...},
  "covariate_deltas":  {"<name>": <float>, ...},
  "statistical_deltas": {"<name>": <float>, ...},
  "candidates": [{"structural": "...", "covariate": "...", "statistical": "..."}],
  "rationale": "<short natural-language reason>"
}
"""

USER_PROPOSER = """System description:
{system_description}

Retrieved literature (optional):
{retrieved_evidence}

Top current hypotheses (posterior weight, signature, fit MSE):
{top_hypotheses}

Produce log-weight deltas and up to {max_candidates} new PMG candidates that
best fill the gaps. Use retrieved evidence to prefer structures supported by
the literature. Output JSON only.
"""


SYSTEM_RESIDUAL_THEORIST = """You are a pharmacometrician analyzing residuals
from a fitted PK/PD model. Diagnose the origin of the residuals and pick ONE
verdict:

  "null_mechanism"  - Residuals are i.i.d. noise with no structure; the
                      system is at equilibrium or below measurement threshold.
  "latent_force"    - Residuals show systematic structure (trend, oscillation,
                      genotype-specific bias). Propose a symbolic force
                      g(t, z; phi) with a specific parametric form.
  "misspecification" - Residuals indicate the structural ODE is wrong;
                      propose a concrete grammar rule change.

Respond with ONLY a JSON object:
{
  "verdict": "null_mechanism" | "latent_force" | "misspecification",
  "confidence": 0.0-1.0,
  "argument": "...",
  "proposed_force": "optional LaTeX, e.g., A*sin(2*pi*t/24 + phi)",
  "affected_parameter": "optional, e.g., CL",
  "suggested_grammar_rule": "optional, e.g., Add TransitCompartment",
  "covariate_to_add": "optional, e.g., CRCL"
}
"""

USER_RESIDUAL_THEORIST = """Fitted mechanism: {mechanism}

Residual summary by subject:
{residual_stats}

Covariates:
{covariate_summary}

Retrieved literature:
{retrieved_evidence}

Diagnose.
"""


SYSTEM_FALSIFIER = """You are an adversarial experimentalist. Given the top
hypotheses, propose a counterfactual population design that maximises
predictive disagreement among them, subject to safety constraints from
the retrieved literature.

Return ONLY JSON:
{
  "design_name": "...",
  "dose": <float>,
  "route": "oral" | "iv",
  "sampling_times": [<float>,...],
  "n_subjects": <int>,
  "enrichment": "random" | "renal_impaired" | "poor_metabolizer" | "heavy_weight",
  "description": "...",
  "safety_flag": "ok" | "warn" | "block",
  "safety_rationale": "..."
}
"""

USER_FALSIFIER = """System description: {system_description}

Top hypotheses:
{top_hypotheses}

Retrieved literature (safety relevant):
{retrieved_evidence}

Propose the most discriminating design.
"""


SYSTEM_EVIDENCE_QUERY = """You construct a concise PubMed / Semantic Scholar
search query to ground a mechanistic claim. Return ONLY JSON:
{
  "query": "<search string>",
  "keywords": ["<kw1>", ...]
}
"""

USER_EVIDENCE_QUERY = """Mechanism: {mechanism}
Residual pattern: {residual_pattern}
Drug: {drug}
Disease: {disease}

Build a short, high-recall query.
"""
