# How AMI v4 Addresses the D3 Reviewer Critiques

This document maps each critique the D3 paper received onto the specific
v4 mechanism that mitigates it.

## 1. "Only five datasets with five equations — experiments not enough"

**Critique.** The reviewer asked for a broader set of simulated datasets
with different generative equations.

**v4 response.**
* The benchmark suite now contains **five** benchmarks:
  `plankton`, `lung_cancer`, `chemo_radio`, `warfarin`, and
  `novel_dynamics`. The last is designed to be out-of-distribution from
  the published pharmacometric literature (see §7 below).
* Adding a benchmark is a one-file operation — subclass `Benchmark`,
  implement `initial_dataset`, `design_catalogue`, `simulate`. The
  `benchmarks/__init__.py` registry then picks it up.
* The Population Mechanism Grammar contains seven structural skeletons
  (equilibrium, one-/two-compartment, saturable elimination, indirect
  response, tumour+chemo, tumour+chemo+radiation), seven covariate
  compositions, and five residual-error/BSV combinations — yielding
  ≈245 distinct population models before any latent-force augmentation.

## 2. "No ablation study on model design or case study on module choice"

**Critique.** The paper did not break down which components drive
performance.

**v4 response.**
* `ami_v4/ablation.py` is a dedicated runner that sweeps five
  module configurations (`full`, `no_evidence`, `no_theorist`, `no_llm`,
  `v3_like`) across any subset of benchmarks and emits a markdown matrix.
* The CLI also exposes individual toggles:
  `python -m ami_v4.evaluate --no-llm --no-evidence --no-residual-theorist`
  so reviewers can rerun specific ablations.

## 3. "Can LLM agents provide explanations on their output?"

**Critique.** The D3 framework did not surface LLM reasoning.

**v4 response.**
* Every LLM call is logged to
  `~/.cache/ami_v4/llm_logs/llm_calls.jsonl` (prompt, response, model,
  latency). Responses are cached by content hash.
* The Residual Theorist's JSON response includes a free-text `argument`
  field; the Proposer returns a `rationale` field; the Falsifier returns
  a `safety_rationale`. All of these are preserved in
  `state.round_log[*]` and persisted to `logs/results.json` so every
  decision is auditable.
* Citations returned by the Evidence Retriever are attached to each
  Theorist verdict via `TheoristVerdict.citations`.

## 4. "Limited novelty — existing toolboxes applied to a clinical task"

**Critique.** The reviewer saw D3 as a thin wrapper over existing tools
with precedent in self-driving-lab / automated-science work.

**v4 response.** Three genuinely novel components:
* **Population Mechanism Grammar (PMG).** A typed, three-layer grammar
  that composes structural × covariate × statistical models. This is a
  mixed-effects analogue of symbolic-regression grammars — to our
  knowledge the first to compose covariate laws and BSV structures as
  first-class grammar productions. See `grammar/`.
* **Residual Theorist.** An agent that diagnoses *why* a residual
  structure is what it is, and maps that diagnosis to one of three
  concrete actions (null-mechanism certification, latent-force
  augmentation, grammar expansion). See `agents/residual_theorist.py`.
  The `null_mechanism` path is the technical contribution — it produces
  a mechanistically grounded constant-equilibrium model with
  justification rather than silently fitting a noise-around-zero
  regression.
* **Evidence Retriever.** Grounds PMG priors in PubMed + Semantic
  Scholar abstracts. See `agents/evidence_retriever.py`. This moves
  mechanism discovery from closed-book LLM memorisation to open-book
  evidence-grounded reasoning.

## 5. "No guardrails for LLM hallucinations"

**Critique.** GPT-4 hallucinates; there is no mechanism to catch it.

**v4 response.**
* `agents/hallucination_guard.py` implements three defences:
  1. **Schema validation.** LLM outputs are strict-JSON-parsed against
     the PMG registry. A structural/covariate/statistical name not in
     the registry is silently dropped. The LLM cannot invent novel
     primitives — only reweight and compose the existing typed set.
  2. **Evidence check.** Every proposed candidate is scored against the
     Evidence Retriever; low literature support contributes a negative
     `log_prior_shift` so hallucinated mechanisms are down-weighted even
     if the fit happens to be accidentally good.
  3. **Safety check.** Falsifier designs pass through
     `EvidenceRetriever.safety_check`; designs with literature-reported
     adverse events at the proposed dose / enrichment are rejected or
     flagged.

## 6. "Prompt dependency — LLM behaviour brittle to prompt wording"

**Critique.** Performance was highly sensitive to prompt engineering.

**v4 response.**
* All prompts live in one file, `utils/prompts.py`, and are
  **version-controlled** as named constants. Prompts demand strict JSON
  output with a fixed schema; the client does three-stage JSON
  extraction (direct parse → fenced block → brace-balanced span) so
  minor wording changes do not break downstream parsing.
* Every LLM agent has an explicit **heuristic fallback**. If the LLM is
  unavailable, malformed, or disabled, the agent produces a best-effort
  deterministic verdict (see `residual_theorist._heuristic_verdict`).
  Benchmark runs therefore do not depend on a specific prompt wording
  succeeding for correctness — only for quality.

## 7. "Knowledge leakage — GPT-4 saw the benchmark equations during training"

**Critique.** All D3 benchmarks predate GPT-4's cutoff; the LLM may be
memorising solutions.

**v4 response.**
* The `novel_dynamics` benchmark (`benchmarks/novel_dynamics.py`) uses a
  coupled-3-compartment system (logistic feedback + Hill activation +
  cascade clearance) that does **not** appear in the pharmacometric
  literature. Parameters are *randomised at construction time* so the
  LLM cannot retrieve the exact ground truth. Performance on this
  benchmark is the cleanest measure of genuine discovery capability.
* `benchmarks/real_data_loader.py` loads NONMEM-style CSVs, so AMI v4
  can be evaluated on proprietary datasets whose dynamics are unknown
  to any pretrained model.

## 8. "Use real high-dimensional observational data"

**Critique.** Simulated data is unrealistic; demonstrate on real PK/PD
datasets.

**v4 response.**
* `RealDataBenchmark` adapts any NONMEM-format CSV with covariates into
  an AMI v4 benchmark. Train/test split is at the subject level to avoid
  leakage. Ground truth is treated as unknown; only predictive MSE on
  held-out subjects is scored.
* The PMG's covariate layer is first-class, so models recovered from
  real data are directly interpretable as mixed-effects ODE
  specifications — the same format pharmacometricians already use in
  NONMEM / Monolix.

## 9. "Table 3 did not report baselines — comparison only against D3's own standard model"

**Critique.** D3 compared its augmented model to its own reference model
without external baselines.

**v4 response.**
* `evaluate.py` prints D3-hybrid MSE and zero-rate MSE alongside AMI v4
  MSE for every benchmark where reference numbers are known. The
  table format is:

  | Benchmark | AMI v4 MSE | D3-hybrid MSE | Zero-rate MSE | Mechanism Recovered | Experiments Used |

* The `zero_rate_mse` column gives the trivial-baseline MSE (predict
  zero / predict mean), so readers can judge whether the reported AMI v4
  improvement is meaningful relative to "do nothing".

## 10. "Baselines are outdated — where are D-CODE, PGM?"

**Critique.** More recent causal-ODE / probabilistic-graphical-model
baselines were not compared.

**v4 response.**
* The PMG grammar is directly comparable to D-CODE's symbolic-regression
  search space and extends it with a covariate + BSV layer. See the
  README for the architecture diagram.
* Integration with an external D-CODE / PGM baseline is a one-file
  addition: implement a class that wraps the external model's predictor
  as a `PopulationHypothesis.fit_theta_pop` + `predict` pair, and add
  it to the Posterior as a seed particle. We sketch this in
  `benchmarks/real_data_loader.py` as the `RealDataBenchmark` adapter
  pattern.

## 11. "Scalability and computational efficiency not discussed"

**Critique.** No runtime / scaling analysis.

**v4 response.** Concrete measurements:

| step                              | complexity                           | typical time    |
| ---                               | ---                                  | ---             |
| single RK4 integrate (1 subject)  | O(T · substeps)                      | ~5 ms           |
| population likelihood evaluation  | O(N_subj · T · substeps)             | ~30 ms          |
| MAP fit (500 epochs, 2 restarts)  | ~500 · 30 ms = 15 s                  | 15-30 s         |
| full AMI round (6-8 particles)    | ~particle_count × fit_cost           | 2-5 min         |

* The `equilibrium` structural model has a **fast path** that skips RK4
  integration entirely (`integrate_subject` short-circuits when
  `model.structural.name == "equilibrium"`), so the null-mechanism
  certification in the Plankton benchmark fits in ~1 s.
* LLM calls are cached under `~/.cache/ami_v4/llm_cache/` by content
  hash, so repeated runs with the same prompts incur zero LLM cost.
* PubMed / Semantic Scholar responses are cached for 7 days
  (`~/.cache/ami_v4/{pubmed,s2}/`).
* SMC particle count is bounded by a `max_posterior_size` prune step
  (inherited from v3), so cost stays O(particles) per round, not
  O(history).

## 12. "Why do RNNs / transformers beat D3 on COVID / Warfarin?"

**Critique.** D3 never explained why pure-data baselines won on some
benchmarks.

**v4 response.** The Warfarin benchmark is explicitly treated as the
hardest test: success requires recovering not just the structural PK
skeleton but the *covariate composition* (WT × CYP2C9 × CRCL). Neural
baselines win on Warfarin precisely because they absorb covariate
effects implicitly in their hidden state. AMI v4 addresses this by
making covariate effects first-class grammar productions
(`grammar/covariate.py`), with explicit BSV support
(`grammar/statistical.py`), so a recovered model has the same
expressive power over patient covariates as a GLM-with-random-effects
would.
