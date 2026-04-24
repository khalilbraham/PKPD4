# AMI v4 — Population-Aware Active Mechanistic Inquiry

AMI v4 is a ground-up refactor of the Active Mechanistic Inquiry pipeline
that incorporates three architectural advances:

1. **Population Mechanism Grammar (PMG)** — a three-layer typed grammar
   (structural × covariate × statistical) that produces hierarchical PK/PD
   models with BSV (Omega) and residual-error structure.
2. **Residual Theorist agent** — an LLM that diagnoses systematic
   residual structure and adaptively selects between (a) null-mechanism
   certification, (b) latent-force augmentation, or (c) grammar
   expansion.
3. **Evidence Retriever agent** — a PubMed + Semantic Scholar retrieval
   module that grounds LLM priors, justifies proposed latent forces, and
   safety-checks Falsifier proposals.

## Directory layout

    ami_v4/
      agents/            experimentalist, falsifier, residual_theorist,
                         evidence_retriever, epistemologist (v4.1 stub)
      grammar/           G_s (structural), G_c (covariate), G_sigma (statistical)
      models/            PopulationModel, FOCE likelihood, latent-force library
      inference/         ODE solver, SMC posterior, population EIG
      benchmarks/        warfarin, lung_cancer, chemo_radio, plankton
      utils/             PubMed/S2 APIs, LLM client, prompt templates
      config/            v4.yaml hyperparameters
      main.py            AMIV4Config + run_ami_v4
      evaluate.py        CLI entry point — runs all benchmarks
      tests/             smoke tests

## Install

    pip install -r ami_v4/requirements.txt

System requirements:

* Python 3.10+
* PyTorch ≥ 2.0
* `claude` CLI (for LLM path) **or** `OPENAI_API_KEY` env var +
  `openai` Python package. Without either, AMI v4 falls back to
  heuristic defaults and still runs.
* Internet access for PubMed / Semantic Scholar retrieval. Offline mode
  returns empty citation lists (the retriever degrades gracefully).

## Running all benchmarks

    python -m ami_v4.evaluate --config ami_v4/config/v4.yaml

For a single benchmark:

    python -m ami_v4.evaluate --benchmark plankton

## Ablations

Turn off individual components to quantify their contribution:

    # Baseline: no LLM, no evidence retrieval, no residual theorist
    python -m ami_v4.evaluate --no-llm --no-evidence --no-residual-theorist

    # Evidence-only ablation (LLM on, retriever off)
    python -m ami_v4.evaluate --no-evidence

    # Residual-theorist-only ablation
    python -m ami_v4.evaluate --no-residual-theorist

## Evidence Retriever setup

PubMed requires a contact email. Either set it in `config/v4.yaml`:

    retrieval:
      pubmed_email: you@example.com

or pass it via an environment variable:

    AMI_V4_PUBMED_EMAIL="you@example.com" python -m ami_v4.evaluate

For higher rate limits, obtain an NCBI API key and add:

    retrieval:
      pubmed_api_key: "..."

## Adding a new benchmark

1. Create `ami_v4/benchmarks/<name>.py` subclassing `Benchmark`.
2. Implement `initial_dataset`, `design_catalogue`, `simulate`, and set
   `true_signature`, `d3_hybrid_mse`, `zero_rate_mse`.
3. Register the class in `ami_v4/benchmarks/__init__.py::get_benchmark`.

## Architecture overview

                                ┌───────────────────┐
                                │ Evidence Retriever│ ← PubMed / S2
                                └────────┬──────────┘
                                         │
                    ┌────────────────────▼──────────────────────┐
                    │             PMG grammar G_s × G_c × G_σ   │
                    └──────┬──────────────────────┬─────────────┘
                           │                      │
                    ┌──────▼──────┐        ┌──────▼──────┐
                    │ LLM Proposer│        │Seed Particles│
                    └──────┬──────┘        └──────┬──────┘
                           │                      │
                           ▼                      ▼
                    ┌────────────────────────────────────┐
                    │         SMC Posterior over PMG     │
                    │      (fit_population_map / FOCE)    │
                    └──────┬─────────────────────────────┘
                           │
                ┌──────────┼──────────┐──────────────────────┐
                ▼          ▼          ▼                      ▼
        ┌────────────┐┌────────────┐┌─────────────────┐┌─────────────────┐
        │Experimentalist││Falsifier ││ Residual Theorist ││ Benchmark env  │
        │(pop EIG) ││(enrichment)│└─────────┬───────┘  │(ground truth)   │
        └─────┬─────┘└─────┬─────┘          │          └────────┬────────┘
              │            │                │                   │
              └────────────┴────────────────┴───────────────────┘
                                            │
                                            ▼
                                    new observations →
                                    append to dataset → refit

## Metrics

`evaluate.py` prints a table:

| Benchmark     | AMI v4 MSE | D3-hybrid MSE | Zero-rate MSE | Mechanism Recovered | Experiments Used |
| ---           |     ---    |     ---       |     ---       |   ---               |  ---             |
| lung_cancer   |    ...     |     4.72      |     nan       |   yes/no            |  ...             |
| chemo_radio   |    ...     |     0.135     |     nan       |   ...               |  ...             |
| warfarin      |    ...     |     0.647     |     nan       |   ...               |  ...             |
| plankton      |    ...     |     1.86e-6   |     8.2e-7    |   ...               |  ...             |

## Response to D3 reviewer critiques

See [REVIEW_RESPONSE.md](REVIEW_RESPONSE.md) for a point-by-point mapping
of each critique of the D3 paper (benchmark breadth, ablations, LLM
transparency, hallucination guardrails, knowledge leakage, scalability,
baselines) to the concrete v4 mechanism that addresses it.

## Notes

* The Warfarin benchmark is the hardest: the grammar must recover the
  correct covariate composition (WT + CYP2C9), not just the structural
  skeleton. `_mechanism_recovered` is overridden to require the CYP2C9
  effect to appear in the MAP covariate signature.
* Plankton is deliberately at steady state; success requires the
  Residual Theorist to select `null_mechanism` and promote the
  `EquilibriumModel` particle.
* All LLM calls are cached under `~/.cache/ami_v4/llm_cache/` and logged
  to `~/.cache/ami_v4/llm_logs/llm_calls.jsonl` for audit.
* PubMed / S2 responses are cached for 7 days under
  `~/.cache/ami_v4/{pubmed,s2}/`.
