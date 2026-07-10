# Authoritative AIBuildAI–DataMaster unified-system plan

Status: **authoritative research and build target, frozen before any canonical-data cell or real
provider request**.

Decision date: 2026-07-10

Owner: Mohan Ganesh

Implementation and evidence workspace: `/home/mohanganesh/aibuildai/pilot` on `iiitsgpu`

This document records the final intent after clarifying that the proposed “after” system is not a
one-way handoff from AIBuildAI to DataMaster. It supersedes that interpretation. The previously
specified fixed-algorithm/DataMaster comparison remains an important causal ablation, but it is only
one part of the final evaluation.

No real Sarvam request and no canonical-data model cell existed when this plan was frozen. Any
scientific change after measurement requires a dated amendment and a separately named result.

## 1. Mission and exact finish line

Build and evaluate an executable, external AIBuildAI–DataMaster research integration in which:

1. AIBuildAI proposes and improves **algorithm states**.
2. DataMaster discovers and improves **data states** through its red-node and black-node machinery.
3. A unified manager treats every evaluated solution as a cell `(algorithm_state, data_state)`.
4. One cost-aware online scheduler decides whether the next action should be a model edge, a data
   edge, or an interaction-confirmation cell.
5. Matrix completion, a cheap anchor, shared memory, and frozen Sarvam gain/cost priors reduce the
   number of expensive full evaluations.
6. One immutable judge owns validation identities, metrics, resource accounting, leakage checks,
   and artifact hashes.
7. The system returns reproducible model/data artifacts, predictions, a cost ledger, and a report—not
   merely conversational recommendations.

“100% complete” means a research prototype and professor-ready evidence package satisfying the
definition of done in Section 16. It does **not** mean that AIBuildAI's private compiled manager has
been patched, that the full DataMaster paper has been reproduced on 75 tasks, or that production
superiority has been established.

## 2. What each parent contributes

### 2.1 AIBuildAI side

AIBuildAI consumes a task and training data, then coordinates model design, implementation, tuning,
evaluation, and aggregation. It can create feature engineering inside candidate code, but its public
artifacts do not expose a persistent, separately searchable external-data dimension. In the unified
system it owns typed **model edges** and emits:

- candidate source/configuration;
- an executable training/prediction artifact;
- out-of-fold predictions when available;
- validation and resource metadata;
- an immutable algorithm-state identifier and SHA-256.

The public V1 product is the bounded runnable product baseline. V2.5 remains documentation and
static-seam evidence unless a valid subscription and supported provider are available. The public
repository does not expose the full private manager implementation, so the integration is an honest
external coordinator and artifact bridge.

### 2.2 DataMaster side

DataMaster holds an algorithm fixed while searching data configurations. Its released DataTree has:

- **red nodes** for external-source discovery and acquisition;
- **black nodes** for cleaning, selection, composition, augmentation, and loader construction;
- a shared Data Pool for reusable dataset artifacts;
- Global Memory for plans, outcomes, provenance, and reusable findings;
- UCB/UCT-style scheduling using downstream validation feedback.

In the unified system it owns typed **data edges** and may change only the admitted data loader/data
state. It may not mutate the algorithm hash, validation universe, metric, or judge.

### 2.3 New contribution

The research contribution is not repository concatenation. It is the coordination layer:

- a common score lattice over model and data states;
- typed and independently enforced edge ownership;
- a shared observation/memory schema;
- additive/low-rank completion of unobserved cells;
- cheap-anchor transfer estimation;
- cost-normalized Sarvam priors corrected by observed rewards;
- an online acquisition policy that chooses model, data, and interaction cells;
- data-state ensembles and a leakage-safe audit trail.

Joint model/data optimization already has prior art, so no “first ever” claim is permitted. The
differentiated claim is a general MLE artifact lattice with completion, anchor screening, strict
separation, and measured cost-aware acquisition.

## 3. Unified architecture

```text
Task specification + canonical data + immutable validation manifest
                              |
                     Unified external manager
                  /               |               \
       model-edge proposal   acquisition policy   data-edge proposal
            AIBuildAI         Sarvam + evidence       DataMaster
                  \               |               /
                    (algorithm_i, data_j) cell
                              |
       immutable evaluator: OOF metric, CPU, wall, RSS, tokens, INR
                              |
          shared memory + Data Pool + prediction/artifact hashes
                              |
      additive completion + anchor transfer + interaction uncertainty
                              |
          next typed edge, stopping decision, or final ensemble
```

### 3.1 State and edge types

- `AlgorithmState`: source/config hashes, parent state, model-edge operation, provenance, estimated
  cost, observed cells, and compatible checkpoint/cache capabilities.
- `DataState`: loader/manifest hashes, parent state, red/black operation, source licenses, row
  ancestry, schema map, contamination audit, and observed cells.
- `CellObservation`: algorithm/data hashes, folds/source/spec hashes, model/data seed, OOF array,
  metric, process CPU, wall time, peak RSS, preparation cost, LLM usage, and failure/censoring state.
- `ModelEdge`: executed through an AIBuildAI artifact adapter.
- `DataEdge`: executed through the pinned DataMaster separated-loader boundary.
- `InteractionEdge`: evaluates a deliberately selected algorithm/data pairing to test where
  additivity or anchor transfer may fail.

### 3.2 Shared memory

The shared memory is machine-readable and append-only. It ingests:

- AIBuildAI candidate plans, artifacts, OOF predictions, failures, and tuning histories;
- DataMaster `memory_tree` records, Data Pool manifests, red/black node plans, sources, and outcomes;
- immutable judge observations and resource ledgers;
- scheduler predictions, uncertainty, action reasons, and observed reward corrections.

No memory record may silently describe “a good dataset” or “a good model” globally. Findings are
bound to a task, algorithm state, data state, source/fold universe, and execution hash.

## 4. Systems that must be compared

The professor-facing study will not compare only “before” and one arbitrary “after.” It will expose
the following systems under matched information and resource accounting.

| ID | System | Legal search actions | Purpose |
|---|---|---|---|
| `C0` | Classical fixed estimators | No agent search | Sanity anchor and reproducible lower-cost reference |
| `A` | AIBuildAI-only | Model edges on baseline data `D0` | Product/runnable “before” |
| `D` | DataMaster-only | Data edges for one preregistered frozen algorithm | Measures the data lever separately |
| `SEQ` | Naive sequential fusion | Finish AIBuildAI, then run DataMaster on the selected model | Strong baseline; this is the one-way handoff, not our proposed after |
| `ALT` | Naive alternating fusion | Alternate model and data actions without completion/anchor intelligence | Tests whether simply merging loops is enough |
| `U` | Proposed unified scheduler | Cost-aware model, data, and interaction edges | Actual “after” system |
| `X` | Exhaustive measured matrix | Evaluate every frozen cell once | Evaluation oracle only; never presented as a deployable system |

### 4.1 Primary system comparison

- **Before:** `A`, the bounded AIBuildAI-only system operating on `D0`.
- **After:** `U`, the unified system operating under the same task, validation universe, and reported
  resource axes.
- **Causal data ablation:** hold one exact AIBuildAI algorithm SHA fixed and compare `D0` with
  admitted DataMaster states. This explains the data contribution but does not define all of `U`.
- **Efficiency oracle:** measure `X` once, then replay all policies against identical cell outcomes.
  This avoids paying to retrain the same cell separately for every policy.
- **Live proof:** additionally run `U` online on a bounded subset so the report demonstrates a real
  decision loop rather than only an offline simulation.

### 4.2 Fairness rules

- Same source rows, validation IDs/order, folds, labels, metric implementation, and test exclusion.
- Same frozen proposal pool for offline policy comparisons.
- Costs reported on separate axes: full-cell evaluations, process CPU, wall time, peak RSS, LLM
  input/output tokens, and INR.
- Show score-versus-cost curves instead of claiming equality from one arbitrary scalar budget.
- Count failed actions and censored runs; never erase them or give them invented favorable scores.
- No policy may inspect an unobserved score.
- Official AIBuildAI/DataMaster paper results are context only. Our smaller CPU/Sarvam study is not a
  direct reproduction and will not claim official medal-rate superiority.

## 5. Research questions and preregistered hypotheses

The original architectural statements become falsifiable hypotheses.

### H1 — Score-matrix structure

Does an additive model fitted only to the `A + D - 1` cross predict unrevealed interaction cells
better than global-mean, row-only, and column-only baselines?

Report additive R², partial R², held-out RMSE, maximum residual, interaction variance, leave-one-cell
out error, and selection regret. Full-matrix R² alone is descriptive and cannot establish H1.

### H2 — Anchor transfer

Do data-state effects measured with the cheap anchor predict direction and magnitude on more
expensive algorithm rows?

Report Pearson/Spearman correlation, slope/intercept, sign agreement, MAE, leave-one-data-state-out
error, bootstrap intervals, and anchor/full-row CPU ratio. A weak result must cause the scheduler to
prefer direct interaction cells rather than being hidden.

### H3 — Acquisition efficiency

Does `U` reduce regret per measured cost relative to random, prior-free UCB1, additive greedy,
Sarvam-prior greedy, `SEQ`, and `ALT`?

The frozen multiclass epsilon is 0.002 log loss from the best measured mean cell. Report area under
the regret-cost curve, regret at 25/50/75/100% cost, epsilon-hit probability, and censored median
cost-to-epsilon. Exact-best time is secondary.

### H4 — End-to-end utility

At matched resource reporting, does `U` either:

1. improve the primary task metric over `A` with a paired uncertainty interval; or
2. remain practically equivalent while reaching an epsilon-optimal solution with materially fewer
   expensive evaluations?

The study is still valid if neither condition holds. The conclusion then rejects or limits the
mechanism instead of changing tasks, seeds, or metrics.

### H5 — Data-state diversity

Does the predeclared D0/D1/D3 probability ensemble improve cost-adjusted performance or diversity
relative to a three-seed D0 ensemble with the same number of members?

Report every component, mean component quality, ensemble quality, diversity dividend, CPU, wall
time, and paired interval.

### H6 — Negative control and abstention

On Detecting Insults, is the in-place data-effect spread practically equivalent to zero under the
already frozen 0.005 binary-log-loss margin, nonzero, or inconclusive? A useful system should be able
to stop or abstain when data search has poor expected value.

## 6. Benchmark scope

### 6.1 Professor-ready pilot

1. **Spooky Author Identification** — primary three-class text task; multiclass OOF log loss.
2. **Detecting Insults in Social Commentary** — binary negative/control task; ROC AUC and binary OOF
   log loss.

Both are supported by the pinned DataMaster release and are CPU-native at this scale. Using two tasks
prevents a single cherry-picked success, while the complete Spooky matrix provides enough structure
for the mechanism screen.

### 6.2 External-data demonstration

The canonical primary comparison uses in-place states. A separately labeled Spooky sensitivity arm
allows DataMaster red-node discovery of public-domain author text only after a rules/licensing
approval artifact. Every source needs URL, author, license/copyright status, retrieval time, raw hash,
schema mapping, and contamination audit. External data never enters validation and is never labeled
canonical Kaggle performance.

### 6.3 Paper-strength extension

After the two-task pilot is complete, select three to six more CPU-feasible text/tabular tasks using
criteria frozen before looking at integration gains:

- present in the pinned DataMaster task/template set;
- public and legally retrievable after user acceptance;
- classification/regression metric supported by the immutable judge;
- data below 1 GB and baseline cell below the frozen runtime threshold;
- no gated/private data and no GPU-only dependency;
- a mix of tasks where data search is expected to help, saturate, or abstain.

This extension is required for a broader workshop-paper claim, but not for the initial professor
demonstration. It receives a separate budget and user authorization.

## 7. Why Kaggle is present

Kaggle is the source of the canonical benchmark inputs and task definitions, not the integration.
The immutable benchmark supplies labels and a fair evaluation universe. DataMaster's red nodes search
candidate external sources or transformations around that task; they do not replace the independent
judge. A valid API token cannot accept competition rules on the user's behalf.

## 8. Implementation roadmap from the current checkpoint

### Phase 0 — Freeze this intent

Deliverables:

- this authoritative plan;
- link from the repository entry point;
- dated RUNLOG decision;
- clean planning commit synchronized to the server.

Exit condition: the final “after” is unambiguously `U`, while fixed-row DataMaster is labeled an
ablation and `SEQ` is labeled a baseline.

### Phase 1 — Stabilize the existing evidence layer

1. Finish and test canonical Kaggle acquisition with source/schema/hash manifests.
2. Finish the product-spec freezer and product comparison analyzer.
3. Reconcile the data-seed namespace so the same data state is reused across separately named specs.
4. Run the complete remote suite and current-run synthetic rehearsals.
5. Commit and synchronize without touching user data, outputs, credentials, or pinned references.

Exit condition: clean worktree, all tests pass, synthetic matrices resume byte-exactly, and the old
fixed-row pilot remains reproducible as one ablation.

### Phase 2 — Implement common state, memory, and edge interfaces

Add versioned schemas and code for:

- `AlgorithmState`, `DataState`, `CellObservation`, and `EdgeProposal`;
- append-only shared memory and Data Pool manifests;
- parent/child DAGs and artifact capability flags;
- a common executor that routes model edges, data edges, and judge calls;
- deterministic serialization, atomic writes, locks, resume, and hash invalidation.

Exit condition: synthetic model/data plugins can create a mixed lattice, survive kill/resume, and
reconstruct the exact shared state from disk.

### Phase 3 — Wire the real parent-system bridges

#### AIBuildAI bridge

1. Run pinned V1.0.2 through the already mock-verified Sarvam gateway.
2. Collect its genuine candidate artifact and notes.
3. Normalize only the accepted artifact to `build_model(seed, threads)`.
4. Freeze its source hash and expose it as an `AlgorithmState`.
5. Preserve product version, prompt, call limits, failures, translations, and redacted logs.

#### DataMaster bridge

1. Configure a bounded pinned DataMaster run through Sarvam's OpenAI-compatible endpoint.
2. Exercise actual initial, red, and black node paths with strict node/call/time ceilings.
3. Seed DataMaster with the frozen candidate through the released separated loader/algorithm format.
4. Import actual DataTree, Data Pool, and memory artifacts into the common schema.
5. Admit only data-loader artifacts that pass the independent AST/hash/ancestry contract.

Exit condition: an actual AIBuildAI artifact and an actual bounded DataMaster red/black branch are
represented in one shared lattice without algorithm drift.

### Phase 4 — Implement the online unified scheduler

1. Initialize with the legal `A + D - 1` cross.
2. Fit additive completion only on observed cells.
3. Estimate anchor-to-row transfer and uncertainty.
4. Ingest frozen Sarvam gain/cost priors without measured outcomes in those prompts.
5. Maintain row/edge visit counts, Q estimates, prior mass, observed cost, and failure state.
6. Select among model, data, and interaction edges using a precisely documented PUCT-style score.
7. Degrade to direct interaction evaluation when transfer/completion uncertainty is high.
8. Stop on cost, epsilon confidence, exhausted legal actions, repeated failures, or explicit gate.
9. Record a full decision trace explaining every selected and rejected edge.

Checkpoint reuse is capability-gated. It is used only when the actual estimator/preprocessing state
supports semantically valid warm starts. Otherwise the report records cache reuse or full retraining;
it never claims checkpoint inheritance merely because the design proposed it.

Exit condition: the online scheduler passes no-oracle tests and reproduces offline choices on a
deterministic synthetic lattice.

### Phase 5 — Acquire and freeze canonical data

1. User personally accepts both Kaggle competition rules.
2. User rotates the exposed Kaggle token and configures the replacement privately on the server.
3. Download only whitelisted public train/test inputs; never download verification/solution labels.
4. Validate schemas, IDs, labels, hashes, sizes, and archive paths.
5. Create immutable folds and exact/cross-fold duplicate audit.
6. Stop for a documented decision if real cross-fold duplicates exist.
7. Fill every pending preregistration hash before any measured cell.

Exit condition: canonical source, fold, spec, runner, dependency, and artifact hashes are frozen.

### Phase 6 — Generate pre-outcome AI artifacts

Before measured grid outcomes:

1. user rotates the exposed Sarvam key and starts the budgeted forwarder through hidden input;
2. collect all frozen score-matrix priors;
3. run the bounded AIBuildAI product candidate generation;
4. run the bounded DataMaster compatibility/search setup and freeze admitted initial proposals;
5. close the provider, audit ledgers/processes, and confirm no key reached disk/logs.

DataMaster's later online search may use outcomes from cells it has legally observed; static Sarvam
priors may not. The two information channels are logged separately.

Exit condition: candidate/proposal hashes and provider ledgers are immutable before the grid.

### Phase 7 — Real smoke and STOP 1

Run only the anchor × D0 × seed 0 canonical cell with eight threads. Verify:

- exact source/fold/spec/artifact hashes;
- correct OOF shape/order/probabilities;
- no validation ancestry in training transformations;
- resource accounting and atomic artifacts;
- replay/analysis refusal of incomplete results;
- no secret or provider process remains.

Present this audit to Mohan. Do not launch the full workers until explicit STOP 1 authorization.

### Phase 8 — Measure each cell once

1. Launch at most five workers × eight logical threads, leaving eight logical threads for the shared
   server and operating system.
2. Complete the primary 60-cell Spooky in-place matrix.
3. Complete the preregistered Insults control matrix.
4. Run the separately approved external sensitivity arm only if its gate exists.
5. Resume rather than repeat completed compatible cells.
6. Preserve every failure and partial artifact in an archive.

Exit condition: complete, compatible OOF matrices with deterministic results tables and no failed
integrity checks.

### Phase 9 — System comparisons

1. Evaluate `A`, `D`, `SEQ`, `ALT`, and `U` against the same measured cell oracle and costs.
2. Compare random, UCB1, additive greedy, Sarvam greedy, and PUCT-style acquisition.
3. Execute a bounded real online `U` run to verify that live decisions match the legal observation
   protocol.
4. Run component ablations: no priors, no completion, no anchor, no shared memory, and no data-state
   ensemble where computationally feasible.
5. Calibrate Sarvam predicted gain/cost against measured outcomes.

Exit condition: every professor-facing number has an immutable input artifact and generation command.

### Phase 10 — Analysis and professor package

Produce:

- a technical report with methods, hypotheses, results, negative findings, threats, and citations;
- a concise professor brief explaining problem, novelty, method, numbers, and next research step;
- an architecture diagram and runnable CLI demonstration;
- score-matrix heatmaps;
- before/after paired plots with uncertainty;
- score/regret-versus-CPU and score/regret-versus-INR curves;
- anchor-transfer and additivity diagnostics;
- ablation and control-task tables;
- a reproducibility appendix containing hashes, commands, environment, failures, and costs;
- a slide deck whose headline uses measured results only.

## 9. Exact professor-facing numbers

### Task-quality table

- task and metric;
- `A`, `D`, `SEQ`, `ALT`, and `U` best observed score;
- paired delta versus `A` with 95% interval;
- individual component and ensemble scores;
- failure count and censoring status.

### Search-efficiency table

- full cells evaluated;
- process CPU and wall time;
- cost-to-epsilon and epsilon-hit probability;
- regret at 25/50/75/100% budget;
- area under regret-cost;
- LLM input/output tokens and INR;
- peak RSS and preparation/model time.

### Data-agent table

- red/black proposals attempted;
- sources discovered, accepted, rejected, and reused;
- rejection reasons: license, schema, contamination, duplicate, size, or contract;
- valid loader yield;
- algorithm-hash violations;
- external/in-place gain and compute.

### Mechanism table

- cross-completion error versus baselines;
- anchor-transfer sign/rank/MAE and CPU ratio;
- Sarvam prior sign/rank/calibration and cost;
- ensemble diversity dividend;
- scheduler ablation deltas.

## 10. Statistical protocol

- Five immutable stratified folds; validation identity never changes across data states.
- Fixed data-state seed independent of model seeds; model seeds 0/1/2.
- Full-precision per-example OOF loss, then aggregate.
- Two thousand stratified paired bootstrap resamples with frozen RNG seed 20260710.
- Multiclass log loss primary for Spooky.
- Binary log loss and official ROC AUC co-primary for Insults.
- Probability averaging primary; rank blending separately labeled if shown.
- Multiple exploratory metrics are labeled exploratory rather than selectively promoted.
- No Kaggle leaderboard/test-label feedback is used for model, data, scheduler, or narrative selection.

## 11. Sarvam budget and credential policy

The available ₹953 credit is an upper account balance, not a spending target. The first complete
two-task pilot receives a **global hard cap of ₹100**, preserving at least ₹853 for later work. Any
extension requires a new user-approved profile before a request.

| Profile group | Maximum reservation |
|---|---:|
| Bounded AIBuildAI V1 primary + separately labeled rescue | ₹25.8 |
| Thirty intended score-matrix priors, 35 attempts maximum | ₹19 |
| Bounded real DataMaster Spooky tree/compatibility run | ₹20 |
| Bounded real DataMaster Insults tree/compatibility run | ₹20 |
| Unified live-manager demonstration | ₹15 |
| Remaining unavailable contingency within the pilot | ₹0.2 |
| **Global pilot maximum** | **₹100** |

Post-primary-failure amendment: the original INR 21/35-attempt AIBuildAI profile remains the primary
product baseline and ended without a candidate. INR 4.8 of the already reserved contingency funds a
separately named eight-attempt, filesystem-confined artifact rescue solely to make downstream bridge
experiments executable. A rescue artifact cannot relabel the primary product outcome as success.

Observed outcome amendment: the rescue also emitted no candidate. The executable mechanism screen
therefore uses a manifest-labeled controlled copy of the already frozen `tfidf_lr` algorithm for
DataMaster and unified cells. System `A` remains a failed/censored product action and is reported on
task completion, calls, tokens, INR, wall time, and candidate count; controlled-bridge scores are not
attributed to AIBuildAI.

Rules:

- No real request uses any key previously pasted in chat.
- The replacement key is entered through hidden input and retained only by the localhost budget
  forwarder process.
- Every profile freezes model, allowed endpoint, attempts, completion ceiling, context admission,
  worst-case INR, timeout, and retry policy before launch.
- The global ledger must reject a request that could exceed either its profile or ₹100 pilot cap.
- Provider errors and missing usage retain their worst-case reservation.
- Prompts, responses, headers, tool arguments, and credentials never enter the budget ledger.
- Mocks, schema tests, and compatibility rehearsals occur before paid traffic.
- STOP 2 is required before any increase beyond ₹100 or any paper-strength task expansion.

## 12. Compute policy

- CPU-first; the unavailable K80 driver is not a blocker.
- The server has 48 logical threads. Full launch is capped at five processes × eight logical threads.
- LightGBM/native BLAS/OpenMP thread counts are fixed per worker.
- One-cell smoke precedes full launch.
- Shared preparation artifacts use locks and are charged once in replay.
- The exhaustive matrix is measured once; policy comparisons replay the same cells.
- A small online subset proves real scheduling without duplicating the entire compute bill.
- GPU use is optional future acceleration only after an administrator repairs the driver.

## 13. Security, rules, and integrity gates

Hard gates:

1. Kaggle rules must be personally accepted by Mohan.
2. Exposed Kaggle and Sarvam credentials must be revoked and replaced.
3. Replacement secrets must never be pasted into chat or committed.
4. External-data use needs a signed rules/license interpretation artifact before retrieval.
5. Test/verification labels and Kaggle solution files are forbidden.
6. DataMaster may never receive validation rows through its loader interface.
7. Any model mutation by a data edge or data mutation by a model edge is rejected.
8. Duplicate/leakage/hash mismatch is a stop, not an automatically waived warning.
9. Full CPU launch requires STOP 1.
10. Budget/task expansion requires STOP 2.

## 14. Risks and honest mitigations

### Private AIBuildAI internals

Risk: the public product is compiled and does not expose a native scheduler hook.

Mitigation: implement a first-class external coordinator in a fork-ready repository, invoke official
product artifacts, and label it an external integration. If private source becomes available, the
same artifact/state contracts become the native hook boundary.

### Sarvam compatibility

Risk: long-horizon tool behavior may differ from the model used in the parent papers.

Mitigation: exact mocks, a one-call smoke, bounded nodes, strict schemas, failure reporting, and no
claim that Sarvam reproduces GLM/Claude results.

### Weak or nonadditive matrix

Risk: data effects may depend strongly on model architecture.

Mitigation: make additivity a hypothesis, measure residual uncertainty, and shift the scheduler to
direct interaction evaluation when transfer is weak.

### Invalid checkpoint inheritance

Risk: changing data may invalidate model/preprocessing state.

Mitigation: capability-gated warm starts only; otherwise reuse immutable caches or retrain and report
the actual marginal cost.

### External-data leakage/licensing

Risk: a score improvement may be invalid or legally unusable.

Mitigation: canonical in-place primary results, separately approved sensitivity results, provenance,
exact/eight-word overlap checks, and source-level rejection.

### Two-task generality

Risk: a professor demo does not support broad general claims.

Mitigation: explicitly call it a mechanism-screening pilot and reserve a preregistered multi-task
extension for paper-strength evidence.

### No positive metric gain

Risk: the unified system may not beat AIBuildAI-only.

Mitigation: preserve negative results. A valid outcome may still show compute savings, calibrated
abstention, failure of anchor transfer, or a boundary where sequential search is sufficient.

## 15. Inputs and approvals needed from Mohan

### Needed now

1. Personally accept the Spooky and Detecting Insults Kaggle rules.
2. Revoke the Kaggle token pasted in chat and generate a replacement; do not send it in chat.
3. Revoke the Sarvam key pasted in chat and generate a replacement; do not send it in chat.
4. If a specific college/professor Git repository is required, provide only its URL. Otherwise the
   default deliverable is the existing GPU repository made fork-ready.

### Needed later

5. Enter replacement credentials privately using the hidden-input server command when requested.
6. Approve or reject the separately presented external-data rules/license interpretation.
7. Give STOP 1 authorization after reviewing the real one-cell smoke audit.
8. Give STOP 2 only if a budget above ₹100 or the paper-strength task extension is desired.

### Not needed

- no GPU driver repair for the pilot;
- no root access;
- no Anthropic/OpenAI key;
- no Max subscription for the bounded V1/external prototype;
- no Serper, Hugging Face, or GitHub token for the initial public-data path;
- no additional credit for the first ₹100-capped pilot.

## 16. Definition of done: 100%

The project reaches 100% only when all applicable items below are true:

- [ ] authoritative plan and claim boundary are committed;
- [ ] clean, tested, reproducible server worktree;
- [ ] canonical sources, folds, specs, dependencies, prompts, and artifacts are hash-frozen;
- [ ] actual bounded AIBuildAI V1 artifact generated through Sarvam;
- [ ] actual bounded DataMaster initial/red/black path executed through Sarvam;
- [ ] AIBuildAI and DataMaster artifacts coexist under enforced typed contracts;
- [ ] shared memory/Data Pool import and resume are demonstrated;
- [ ] online unified scheduler operates without oracle access;
- [ ] classical, AIBuildAI-only, DataMaster-only, sequential, alternating, unified, and exhaustive
  comparison definitions are executable;
- [ ] Spooky and Insults canonical runs complete under STOP/budget gates;
- [ ] offline replay and bounded live-online scheduling are both complete;
- [ ] primary hypotheses, ablations, negative control, failures, and uncertainty are reported;
- [ ] all LLM tokens/INR and CPU/wall/RSS costs are reconciled;
- [ ] no secret, test label, leakage violation, or unapproved external source entered an artifact;
- [ ] professor report, brief, figures, slides, demo commands, and reproducibility appendix exist;
- [ ] every headline statement links to an immutable measured artifact or primary source;
- [ ] limitations clearly state external integration, small-task scope, and unsupported claims.

At the time this document was created, the project was estimated at **45% of this complete finish
line**: research/design, the immutable evaluator, contracts, budget gateway, full-matrix mechanics,
synthetic rehearsals, and offline replay existed; actual parent-system live integration, online
coordination, canonical data, real experiments, and professor artifacts remained.
