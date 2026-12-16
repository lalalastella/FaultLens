# FaultLens: Cost-Aware Active Failure Diagnosis with Selective RAG

FaultLens is an academic AI research system for diagnosing software failures under
limited evidence and nonuniform investigation costs. It combines root-cause
classification, active diagnostic action selection, retrieval-augmented language
models, and learned policies that invoke retrieval only when its expected value
justifies the added latency and risk of distraction.

The project asks two practical questions:

1. Which observation should a diagnostician request next when actions have different
   costs and the root cause is uncertain?
2. When should an LLM receive retrieved examples—and when is retrieval more likely to
   distract it than help it?

> **Evaluation grain.** The benchmark contains **32 independent synthetic causal
> scenarios** across eight root-cause classes. Each scenario generates 12 paired
> robustness variants, yielding **384 correlated incident variants** per condition.
> Statistical intervals therefore resample scenarios, not individual variants.

## Findings at a glance

| Finding | Result | Evidence boundary |
| --- | --- | --- |
| Selective RAG preserves 9B accuracy at lower cost | Learned gate: **0.794 accuracy**, 34.4% RAG invocation, 2.703s estimated sequential latency; Always RAG: 0.792, 100%, 4.050s | The +0.003 accuracy difference is **not statistically resolved**: scenario 95% CI [-0.021, +0.023] |
| Selective RAG helps the smaller model | 2B confidence gate: **0.456 accuracy** vs. 0.401 for Never RAG, with 28.4% RAG invocation | Difference +0.055; scenario 95% CI [+0.016, +0.107] |
| Retrieval quality matters | On 32 clean cases, Gold-only context raises 2B accuracy from 0.438 to 0.688; Gold + hard distractor lowers it to 0.281 | Gold is a same-label relevance proxy, not human annotation |
| Calibrated evidence updates improve active diagnosis | Rule-based actions with the Bayesian updater reach **0.906 final accuracy** at 3.25 average cost and +0.983 entropy reduction | 32 held-out scenarios; several policy accuracy differences remain uncertain |
| Artifacts are independently checkable | **1,040 saved-result and artifact checks, 0 failures** | Canonical offline run `20260828T214559Z_10474df3d2` |

![Active diagnosis pipeline](output/presentation/figures/figure-1-active-diagnosis-pipeline.svg)

## Problem formulation

Given incident evidence \(x\), FaultLens maintains a belief over eight root-cause
classes. At each step, a policy may stop and predict or choose a diagnostic action
\(a\) with cost \(c(a)\). The action reveals an outcome that updates the belief; the
episode is constrained by a four-action, eight-cost-unit budget.

Retrieval introduces a second decision. For an LLM prediction, a gate chooses between
instruction-only inference and RAG using cross-fitted signals such as initial model
confidence, retrieval quality, and interaction features. The goal is not to maximize
retrieval frequency, but to trade off diagnostic value, harmful context switches,
model calls, and latency.

## System and methodology

```text
incident evidence
      │
      ├──► leakage-safe classifier ──► root-cause belief
      │                                      │
      │                                      ├──► cost-aware action policy
      │                                      │       └──► observed outcome ──► Bayesian update
      │                                      │
      │                                      └──► stop and diagnose
      │
      └──► instruction-only LLM ──► Selective RAG gate
                                          ├── skip retrieval
                                          └── retrieve training-only examples ──► RAG LLM
```

The research stack includes:

- leakage-safe public, label, and simulator-only data surfaces;
- four stratified scenario-group folds with every causal scenario confined to one
  held-out fold;
- rule, TF-IDF/logistic-regression, nearest-neighbor, and frozen Qwen baselines;
- six budget-aware action policies, including expected information gain and
  cost-adjusted expected information gain;
- a validation-calibrated Bayesian outcome-code belief updater;
- controlled Gold, hard, mixed, random, and natural retrieval conditions;
- grouped, four-fold cross-fitted Selective RAG gates; and
- scenario bootstrap intervals, paired comparisons, output validation, prompt
  provenance, caching, and saved diagnostic traces.

## Controlled retrieval: help, harm, and distractors

![Controlled retrieval experiment](output/presentation/figures/figure-5-controlled-retrieval-help-harm.svg)

The controlled 32-scenario study separates evidence relevance from the presence of
retrieval itself. Qwen 2B is particularly fragile: Gold-only context improves
accuracy by +0.250 (95% CI [+0.094, +0.438]), while Gold mixed with a hard distractor
changes accuracy by -0.156 (95% CI [-0.281, -0.031]). Qwen 9B is more robust, reaching
0.906 with Gold-only context and 0.719 with hard-only context.

A blinded automated audit covers all 132 unique Natural Top-3, Gold-only, and
hard-only query–demonstration pairs. Two isolated LLM judges reach 0.780 raw agreement
and 0.832 quadratic weighted kappa before adjudication. Natural Top-3 pairs are judged
useful 43.8% of the time and potentially misleading 22.9% of the time. These are
automated diagnostic judgments, not human relevance labels.

## Selective RAG: accuracy–cost trade-off

![Selective RAG trade-off](output/presentation/figures/figure-6-selective-rag-tradeoff.svg)

| Model and policy | Accuracy | Macro F1 | RAG rate | Harmed switches | Mean calls | Estimated sequential latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 2B, Never RAG | 0.401 | 0.353 | 0.000 | 0 | 1.000 | 1.027s |
| Qwen 2B, Always RAG | 0.411 | 0.405 | 1.000 | 45 | 2.000 | 2.066s |
| Qwen 2B, Confidence gate | **0.456** | 0.426 | **0.284** | **3** | 1.284 | **1.328s** |
| Qwen 9B, Never RAG | 0.677 | 0.667 | 0.000 | 0 | 1.000 | 2.001s |
| Qwen 9B, Always RAG | 0.792 | 0.792 | 1.000 | 14 | 2.000 | 4.050s |
| Qwen 9B, Learned gate | **0.794** | **0.796** | **0.344** | **6** | 1.344 | **2.703s** |

Latency is reconstructed from saved per-call timings and assumes sequential execution:
the instruction-only call occurs first, followed by a RAG call only when the gate
invokes it. It is an estimated, hardware-dependent systems measure—not wall-clock
latency for a parallel or production deployment.

## Cost-aware diagnostic policies

![Diagnostic action-selection costs](output/presentation/figures/figure-3-average-diagnostic-cost.svg)

The active loop exposes ten label-independent diagnostic actions with different
costs. A legacy updater appended observations to incident text and repeatedly ran a
normalized TF-IDF classifier; this diluted the initial evidence and increased entropy.
The calibrated updater instead learns training-only outcome likelihoods, selects
smoothing and update strength on validation transitions, and applies Bayes' rule only
after an action reveals its outcome category.

With the corrected updater, all six policies reduce entropy on average (+0.628 to
+0.983). Rule-based, fixed-order, and cheapest-first policies each reach 0.906 final
accuracy at average costs of 3.25, 3.88, and 3.81. The broad supported conclusion is
improved probability quality, entropy behavior, and cost—not a universal
statistically significant accuracy gain for every policy.

## Experimental rigor

- **No scenario leakage:** retrieval and model fitting use training scenarios only;
  calibration uses validation scenarios; final metrics use untouched held-out groups.
- **Private evaluation surfaces:** public incident evidence is separated from labels
  and simulator-only oracle outcomes.
- **Paired robustness design:** each causal scenario produces the same 12 deterministic
  variants, but the 384 rows are never treated as independent samples.
- **Failure-aware LLM evaluation:** invalid outputs count as incorrect and are recorded
  rather than silently replaced.
- **Cross-fitted policies:** deployable Selective RAG thresholds and learned weights are
  fit on three folds and applied to the fourth; the Oracle gate is reported only as an
  unattainable upper bound.
- **Reproducible artifacts:** manifests, predictions, metrics, prompts, validation
  receipts, uncertainty tables, traces, figures, and report sources are committed.

## Quick start

FaultLens requires Python 3.10 or newer. The offline implementation has no required
third-party runtime dependency; `pytest` is the only development extra.

```bash
git clone https://github.com/lalalastella/FaultLens.git
cd FaultLens
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python3 -m pip install -e '.[dev]'
pytest -q
```

Regenerate and audit the dataset, then run the offline experiment suite:

```bash
python3 scripts/generate_dataset.py --seed 175 --variants 12
python3 scripts/audit_dataset.py
python3 scripts/run_experiments.py --seed 175 --epochs 60
python3 scripts/validate_experiment.py output/experiments/YOUR_RUN_ID
```

Regenerate the committed research analyses without making new diagnostic LLM calls:

```bash
python3 scripts/analyze_controlled_rag.py
python3 scripts/run_selective_rag.py
python3 scripts/run_a6_statistics.py
python3 scripts/run_c1a_relevance_audit.py analyze
python3 scripts/run_b0_updater_audit.py
```

For local frozen-model experiments, install [Ollama](https://ollama.com/) and use the
platform launchers:

```bash
./run_qwen2b.sh smoke
./run_qwen2b.sh full
./run_qwen9b.sh full
```

Windows equivalents are `run_qwen2b.bat` and `run_qwen9b.bat`. Full mode evaluates
all 32 scenarios and 12 variants across four folds: 384 held-out cases per condition
and 768 LLM calls for an instruction/RAG pair. The optional sentence-embedding
baseline requires `sentence-transformers`; run
`python3 scripts/run_embedding_experiment.py --model all-MiniLM-L6-v2`.

## Research contributions and provenance

This repository records two stages of work:

- **Original collaborative project — Stella (Yuxuan) Jiang and Bingxi Jiang:** the
  initial benchmark, active-diagnosis system, baseline classifiers and policies,
  simulator, LLM/RAG integration, tests, and course reports. Bingxi Jiang contributed
  testing, LLM experiment integration, bug fixes, and Qwen 9B experiment execution.
- **Research expansion led by Stella Jiang:** reliability analysis; controlled
  retrieval and distractor experiments; deterministic context construction; Selective
  RAG design and grouped cross-fitted evaluation; scenario-aware statistical analysis;
  blinded automated relevance audit; and the calibrated Bayesian diagnostic belief
  updater. Stella also designed the core repository architecture and reproducibility
  workflow and consolidated the final research artifacts.

The attribution above follows the preserved Git history and the recorded
[research-expansion plan](docs/research-expansion-plan.md). Historical reports and
all original commits remain intact.

## Limitations

- The benchmark is synthetic and has only 32 independent causal scenarios (four per
  class); generalization to production incidents is untested.
- The 384 variants increase robustness coverage, not independent sample size.
- Gold retrieval is a same-label proxy, and the relevance audit uses automated judges
  rather than human experts.
- Local frozen Qwen models, prompts, hardware, and retrieval corpus constrain the
  findings; sequential latency is reconstructed from saved local calls.
- Selective RAG gates are cross-fitted on this benchmark and need external validation.
- Oracle policies use outcome truth and are analysis-only upper bounds.

## Repository guide

| Path | Purpose |
| --- | --- |
| [`src/`](src) | Dataset, classifiers, retrieval, simulator, policies, belief updates, Selective RAG, and statistics |
| [`tests/`](tests) | Unit and artifact-validation tests |
| [`scripts/`](scripts) | Dataset, experiment, analysis, validation, and report entry points |
| [`data/`](data) | Base scenarios plus separated public/private generated artifacts |
| [`output/research/`](output/research) | Controlled retrieval, Selective RAG, statistical, relevance-audit, and updater results |
| [`output/experiments/`](output/experiments) | Versioned offline experiment runs and traces |
| [`docs/research-protocol.md`](docs/research-protocol.md) | Leakage boundaries, estimands, and statistical protocol |
| [`docs/dataset.md`](docs/dataset.md) | Dataset card and scenario/variant distinction |
| [`output/pdf/Project_Final_Report_Group8.pdf`](output/pdf/Project_Final_Report_Group8.pdf) | Preserved original collaborative report |

Detailed results: [controlled retrieval](docs/a4-controlled-results.md) ·
[Selective RAG](docs/a5-selective-rag-results.md) ·
[scenario-aware statistics](docs/a6-statistical-results.md) ·
[calibrated updater](docs/b0-active-updater-results.md) ·
[automated relevance audit](output/research/phase-5-relevance-audit/report.md)
