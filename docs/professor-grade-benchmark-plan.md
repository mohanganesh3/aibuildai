# Professor-grade benchmark plan

Status: proposed replacement for the current one-task headline

Date: 13 July 2026

## Decision

The existing pilot is not sufficient for a top-level claim that an AIBuildAI–DataMaster integration
outperforms either parent system. It contains a real prospective external-data result and useful
falsification evidence, but it has only one prospective external-source task, the live AIBuildAI product
arm emitted no candidate, and the released DataMaster path was exercised only through a bounded
compatibility bridge.

The next deliverable will therefore be a benchmark, not another narrative report. The benchmark must
answer two different questions with two different tracks:

1. **Official-task validity:** can the integrated system produce valid, privately graded submissions on
   a small but diverse subset of the same MLE-Bench Lite tasks used by the parent work?
2. **Integration mechanism:** does a typed joint model–data scheduler find better cells at lower measured
   cost than strong alternatives such as sequential search, additive completion, random search, and
   exhaustive search?

No aggregate result from the micro-suite will be presented as the 75-task AIBuildAI medal rate or the
22-task DataMaster medal rate.

## What the parent evaluations actually establish

| Work | Evaluation unit | Scope | Budget | Primary result style |
|---|---|---:|---:|---|
| AIBuildAI v1 | End-to-end agent run on an MLE-Bench competition | 75 competitions | 24 h, 24 vCPU, 256 GB RAM, 1× A100 per task | Any-medal rate; 63.1% overall; detailed modality/task comparisons |
| MLE-Bench canonical guidance | Independent agent seed on a private competition split | 75 full / 22 Lite | Default 24 h, 36 vCPU, 440 GB RAM, 1× A10 | Mean any-medal rate ± one SEM over at least 3 seeds |
| DataMaster | Data-only tree search with fixed training code | 22 MLE-Bench Lite tasks | 12 h and equal training compute per task | Medal/gold rate, task gain, overcome rate, API/time cost |
| DataMaster PostTrainBench | Open-world data discovery for a fixed base model | 7 capabilities | 12 h and equal training compute | Per-task accuracy and macro average |

The important implication is methodological: a professor-grade comparison needs official hidden grading,
multiple tasks, multiple agent seeds, explicit resources, valid-submission rate, and cost. A cross-validation
matrix on one public dataset cannot substitute for that.

Primary sources:

- [AIBuildAI paper](https://arxiv.org/abs/2604.14455)
- [AIBuildAI official repository](https://github.com/aibuildai/AI-Build-AI)
- [DataMaster paper](https://arxiv.org/abs/2605.10906)
- [DataMaster official repository](https://github.com/sjtu-sai-agents/DataMaster)
- [MLE-Bench official repository](https://github.com/openai/mle-bench)

## Exact meaning of “integrated AIBuildAI + DataMaster”

The primary integrated arm is complete only if all of the following happen without a manually inserted
winning algorithm or data state:

1. A task description and the public training files enter the system.
2. The model-side agent emits an executable candidate artifact containing plan, code/plugin, config,
   validation predictions, metric, and content hashes.
3. The data-side agent receives that candidate through the released loader/algorithm boundary, searches
   or abstains, materializes executable data states, and records source/license/provenance hashes.
4. A common immutable judge evaluates typed `(algorithm_state, data_state)` cells on frozen folds.
5. A joint scheduler chooses which cell to evaluate next and stops under a predeclared rule.
6. The selected cell produces an official MLE-Bench-format submission.
7. The private grader evaluates the submission only after all search decisions for that run are closed.

### Current implementation against that definition

| Requirement | Current state |
|---|---|
| Typed joint cell and edge ownership | Implemented |
| Immutable grouped judge, hashes, resume, cost ledger | Implemented |
| Data-source search plus legal/provenance gate | Implemented in a bounded open-red bridge |
| Data operations executable through a loader contract | Implemented for the pilot tasks |
| Live structural scheduler and exhaustive oracle | Implemented |
| Official AIBuildAI-emitted candidate | **Not implemented: product run emitted no candidate** |
| Full released DataMaster tree inside the product flow | **Not implemented** |
| Checkpoint inheritance along joint lattice edges | **Not implemented** |
| Multi-task official MLE-Bench grading | **Not implemented** |

The current system is therefore a mechanism prototype, not the final parent-to-parent integration.

## Benchmark name and structure

Working name: **JointSearch-MicroBench v1 (JSMB-6)**.

JSMB-6 is an explicitly small, official-task subset. It is not “MLE-Bench Lite.” It reuses the official
competition preparation and private grading protocol so that each task score and medal threshold remains
meaningful, while avoiding a false comparison between six tasks and the parent papers' 22/75-task
aggregate rates.

### Frozen task suite

The Kaggle API can enumerate files for all six tasks with the user-provided token, and the pinned
DataMaster tree contains loader-format templates for all six.

| Competition | Modality / metric family | Raw size class | Why it is included | Data-agent challenge |
|---|---|---:|---|---|
| `spooky-author-identification` | Text, multiclass log loss | ~1 MB | Direct overlap with both papers and the existing pilot | External author corpora; deduplication; domain overlap |
| `nomad2018-predict-transparent-conductors` | Tabular regression | ~6 MB | DataMaster reports a material gain; tests non-text transfer | External materials records, feature construction, or abstention |
| `leaf-classification` | Image + tabular features, multiclass log loss | ~35 MB | DataMaster reports one of its strongest low-cost gains | External leaf datasets and modality alignment |
| `denoising-dirty-documents` | Image-to-image, RMSE | ~35 MB | Different output type; tests synthetic data and transforms | Clean-image acquisition, corruption model, leakage control |
| `text-normalization-challenge-english-language` | Seq2seq/token normalization | ~70 MB raw | Different objective and structured output | Lexicons/rules/external text resources; long-tail coverage |
| `aerial-cactus-identification` | Binary image classification/AUC | ~24 MB | Public AIBuildAI task; saturated negative control in DataMaster | The correct action may be to abstain from external data |

The suite intentionally contains positive, interaction-heavy, and likely no-gain tasks. A benchmark in
which every task is chosen because external data is known to help would not test a data agent.

## Two benchmark tracks

### Track A — official private grading

For each task and each agent seed:

1. Prepare the official MLE-Bench public/private split.
2. Place private labels behind the official grader; agents cannot read them.
3. Run each executable system under the same wall, process, memory, token, and INR ceilings.
4. Require a syntactically valid submission even when a system fails to improve.
5. Close the run manifest before grading.
6. Grade once and append the immutable result.

Track A answers whether the systems build working submissions and whether the selected integration
improves true held-out performance.

### Track B — bounded joint-lattice mechanism test

For each task, build a small frozen lattice with:

- three model states: cheap anchor, model-agent candidate, and one diverse alternative;
- five data states: original, deterministic clean, task-specific transform/augmentation, one admitted
  external/source state, and an abstain/no-op control;
- three model seeds per physical cell.

The 15-cell logical matrix is small enough to reveal exhaustively after the live policies stop. This makes
regret and search cost observable rather than inferred.

Track B answers whether the proposed integration mechanism saves work. It cannot be replaced by the
official score table because the oracle cell and unevaluated counterfactuals are not visible there.

## Systems that will be compared

| ID | System | What changes | Claim boundary |
|---|---|---|---|
| `I0` | Released initial pipeline | Nothing | Fixed reference point |
| `A-open` | Open, paper-faithful AIBuildAI-compatible emitter | Model/code only; original data | Not official AIBuildAI product performance |
| `D-released` | Released DataMaster-compatible data search | Data only; fixed `A-open` candidate | Must use released loader boundary and provenance rules |
| `NAIVE` | Naive alternating joint search | Model and data; no completion/transfer model | Controls for “just add a fourth sub-agent” |
| `SEQ` | Sequential row-then-column search | Model baseline sweep, then data sweep on best row | Primary scheduler baseline |
| `ADD` | Additive matrix completion | Cross plus predicted best cell | Tests the additivity hypothesis |
| `U3` | Calibrated interaction-aware joint scheduler | Typed lattice, probes, cost-aware stop | Proposed integration policy |
| `RAND-k` | Count-matched random search | Same evaluated-cell count as U3 | Stochastic baseline, 10,000 offline replays |
| `X` | Exhaustive lattice | All cells | Oracle/reference only; not a deployable competitor |

### Why `A-open` is necessary

The public AIBuildAI repository distributes the engine as a subscription/provider-gated binary rather
than editable manager/designer/coder/tuner source. The measured V1 product attempt through the Sarvam
compatibility gateway emitted no candidate. Calling a hand-written TF-IDF plugin “AIBuildAI” would be
scientifically false.

`A-open` will instead be labeled as an open paper-faithful adapter:

- Sarvam manager/designer emits a typed JSON plan from a frozen task-specific template library;
- a deterministic compiler produces the executable plugin and rejects unrecognized operations;
- a bounded tuner evaluates declared configurations on the frozen public validation folds;
- the final artifact uses the AIBuildAI public output shape: plan, code/plugin, config, result, OOF,
  checkpoint where applicable, inference/submission script, and manifest;
- three independent agent seeds measure generation variance.

This gives the data agent a genuine generated algorithm artifact without pretending that the closed
AIBuildAI binary succeeded. The official AIBuildAI V1 failure remains a separate row.

## Data-agent behavior

The red path must search rather than receive a secretly preselected source.

1. Freeze a query/task card without target outcomes.
2. Search public catalogs/web endpoints and record every candidate.
3. License-, schema-, modality-, label-, size-, and leakage-gate candidates deterministically.
4. Allow Sarvam to rank only the eligible catalog records and to abstain.
5. Materialize the chosen source through the released DataMaster loader boundary.
6. Deduplicate against public train, public validation, and private-test hashes without exposing private
   contents.
7. Record rejected sources and reasons, not only the winner.

At least three tasks must exercise a real external-source edge. At least one task must retain an eligible
abstention/no-op state as the expected negative control.

## Metrics

### Track A primary metrics

- Official private competition score, in the original direction.
- Any-medal and gold-medal indicator for each task.
- **Micro medal rate** over the six named tasks, mean ± one SEM over three agent seeds.
- Direction-normalized gain using DataMaster's published median-to-gold normalization.
- Valid-submission rate and end-to-end completion rate.
- Non-degradation rate across tasks.
- Public-validation/private-test rank correlation across candidate cells.

The six-task micro medal rate will always be labeled with its denominator and task list. It will not be
placed on the same axis as 63.1%, 68.18%, or 70.7% without a visible “not comparable” marker.

### Track B primary metrics

- Selection regret against exhaustive `X`.
- Process CPU seconds, wall seconds, peak RSS, and evaluated-cell count.
- Regret-adjusted cost and area under the regret–cost curve.
- Exact-best and epsilon-best success rate.
- Additive-completion RMSE/max residual.
- Anchor-to-candidate transfer correlation and calibration error.
- U3 win/tie/loss against `SEQ` by task.

### Data quality and safety metrics

- Exact/fuzzy overlap removed, grouped by source and target role.
- License/provenance coverage.
- Number of discovered, eligible, rejected, failed-to-load, and used datasets.
- External-data dose and class/domain composition.
- Worst-group metric and per-domain change where groups exist.

### Cost metrics

- Sarvam calls, prompt/completion tokens, and INR by system and task.
- Training process CPU/GPU minutes by system and task.
- Cost per valid submission, cost per medal, and cost to best observed cell.
- Failure cost, not only successful-run cost.

## Repetition and statistical analysis

- Three independent **agent seeds** per system/task, as recommended by MLE-Bench.
- Three model seeds per Track B cell.
- Frozen public folds and a separate official private grade.
- Paired task/seed comparisons; no unpaired t-test over individual examples.
- Hierarchical bootstrap over task then seed for cross-task deltas.
- Per-example or per-group bootstrap for within-task metrics when predictions are available.
- All failed/censored runs remain in denominators.

Six tasks do not provide high-powered cross-task inference. Confidence intervals will be reported, but
the result will be framed as a micro-benchmark replication, not a universal performance theorem.

## Predeclared claim gates

### Gate 1 — end-to-end integration

Pass only if `A-open + D-released + U3` produces a valid privately gradeable submission on at least
five of six tasks and all successful runs contain both a generated algorithm manifest and a generated
data-state manifest.

### Gate 2 — data-agent value

Pass only if `D-released` improves the fixed `A-open` candidate on at least three tasks, does not cause
material degradation on more than one task, and the negative-control task either abstains or remains
within a predeclared equivalence margin.

### Gate 3 — integrated performance

Pass only if the integrated arm has positive paired direction-normalized gain versus `A-open` and the
task-level bootstrap interval does not cross zero. If the interval is inconclusive, report “promising but
underpowered,” not superiority.

### Gate 4 — scheduler contribution

U3 must beat `SEQ` on mean regret-adjusted cost and win on at least four of six tasks. Finding the same
cell as exhaustive is not enough. If U3 fails, the system contribution becomes the joint artifact/evidence
contract and `SEQ` remains the recommended scheduler.

### Gate 5 — evidence integrity

Pass only with zero private-label reads, zero unapproved sources, zero missing output hashes, byte-exact
resume on completed cells, and a complete cost ledger including failures.

## Compute and budget plan

The parent evaluations used A100/H20-class GPUs for 12–24 hours per task. That cannot be reproduced
honestly on the current K80 server while the NVIDIA driver is unavailable.

The micro-suite is therefore CPU-first and resource-matched internally:

- at most 40 of 48 CPU threads;
- maximum six concurrent workers with bounded BLAS/OpenMP threads;
- per-cell timeout and RSS ceiling frozen before outcomes;
- low-fidelity Track B cells followed by full training only for selected Track A submissions;
- no metric comparison to parent GPU results unless the exact released code, split, and grader match;
- Sarvam budget ceiling far below the available ₹953 credit, with per-system/task ledgers and a global
  fail-closed cap.

Expected scale after feasibility dry-runs: roughly 270 physical Track B fits plus 54 official system/task/
agent-seed submissions. The exact timeout and INR ceiling will be frozen after code-only dry-runs and
before private grades.

## GitHub-ready evidence package

The repository will expose the benchmark before the redesigned PDF:

```text
benchmarks/jsmb_v1/
  README.md                 # benchmark card and honest headline
  tasks.yaml                # frozen tasks, metrics, rules, hashes
  systems.yaml              # exact system definitions and budgets
  preregistration.json      # hypotheses, gates, timestamps, commit hashes
  runs.csv                  # one row per system/task/agent seed
  cells.csv                 # Track B physical-cell results
  scorecard.csv             # task/system aggregate table
  cost_ledger.csv           # tokens, INR, CPU/wall/RSS, failures
  provenance.jsonl          # discovered/eligible/rejected/used sources
  evidence_manifest.json    # SHA-256 identity of every headline artifact
  figures/                  # generated only from the machine-readable files
```

The benchmark README will include:

- one primary scoreboard with official task scores;
- one search-efficiency scoreboard;
- one completion/failure table;
- per-task expandable evidence links;
- a visible claim-boundary panel;
- exact reproduction commands.

## Report and slide redesign

The current box-heavy documents are provisional and will not be delivered as the final professor
version.

- Use generated artwork only for the cover and conceptual model–data-search illustration.
- Never use image generation for a numerical result, chart, or table.
- Generate every numerical visual directly from `scorecard.csv`, `cells.csv`, or the cost ledger.
- Use an editorial layout with whitespace, large full-width evidence figures, short captions, and one
  argument per page/slide.
- Put the official-task scoreboard before architecture.
- Show failures and non-comparable parent numbers on the same page as the headline.
- End with the exact decision gates and the next experiment, not a generic “thank you.”

## Implementation order

1. Freeze JSMB-6 task/rule manifests and prepare official splits without exposing private labels.
2. Implement and contract-test the open AIBuildAI-compatible emitter.
3. Bind released DataMaster loader artifacts and red/black provenance to the candidate manifest.
4. Generalize the immutable judge across classification, regression, seq2seq, and image-to-image tasks.
5. Implement `I0`, `A-open`, `D-released`, `NAIVE`, `SEQ`, `ADD`, `U3`, `RAND-k`, and `X` runners.
6. Dry-run schemas/timeouts only; freeze budgets and preregistration.
7. Run Track B live policies, close ledgers, then reveal exhaustive matrices.
8. Run Track A selected submissions and grade once.
9. Build the GitHub scorecard and audit every headline against source artifacts.
10. Generate the new report/deck visuals and perform page-by-page/slide-by-slide inspection.

## What would be genuinely impressive

A defensible result is not “our six-task percentage is larger than AIBuildAI's 75-task percentage.” A
defensible result would be:

> On six named official MLE-Bench Lite tasks and three independent agent seeds, the open integrated
> system produced valid private submissions on at least five tasks, improved its generated model-only
> baseline on a majority of tasks, and its joint scheduler reduced regret-adjusted search cost versus
> sequential search under a fixed resource budget, with complete source and failure provenance.

If the scheduler loses again, the honest result is still useful: the benchmark can establish that external
data and joint artifact contracts help while sequential search is the correct scheduler. That is stronger
research than hiding a failed scheduling hypothesis.
