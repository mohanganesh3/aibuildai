# Coordinating Model and Data Search: a DataMaster + AIBuildAI integration study

This repository holds a design for integrating the DataMaster data-side agent with the AIBuildAI
model-side agent as a single search over `(algorithm state, data state)` cells, together with the
evidence layer built to test that design. The evidence is produced at low cost on CPU, with every
model call budget-metered, every input pinned by hash, and the study preregistered.

The goal is not to declare superiority over either parent system. It is to measure whether the
assumptions the design depends on actually hold, and to build an honest, reproducible harness for a
larger graded comparison.

## The idea

AIBuildAI searches the algorithm side. From v1 to v2 its low and medium complexity tiers improved
(up to 81.82 and 73.68 percent medal rate), while the reported high-complexity number stayed at
46.67 in both versions. That does not prove a model-side ceiling, but it motivates the missing lever.
DataMaster measures that lever directly: with the algorithm frozen, data-side search alone lifts
MLE-Bench Lite from 35.91 to 68.18, at a cost of roughly 719 minutes and 2.69M input tokens per task.

The obvious integration, adding DataMaster as a fourth sub-agent, makes the joint space an `n` by `m`
matrix of algorithm states by data states in which every cell is a full training run. That is
untenable at DataMaster's per-row cost, and ML-Master 2.0 shows that giving an agent both levers
without structure underperforms a structured data-only specialist on data-centric tasks.

So the design question is what makes the `(algorithm, data)` matrix affordable. The proposal rests on
three structural assumptions that the papers make plausible but do not test:

1. **Additivity.** The score matrix is approximately `f(a) + g(D)`, so about `n + m` evaluations plus
   a few interaction probes can recover it instead of `n * m`.
2. **Cheap-anchor transfer.** Data-state value moves a small distilled model in the same direction it
   moves the full candidate, so the expensive search can run against the anchor with a per-task
   exchange rate.
3. **Incremental evaluation.** Data states form a DAG and model states form chains, so checkpoints can
   be inherited along lattice edges.

On top of these, one budget-aware scheduler runs over one typed lattice, with data edges passing
through DataMaster's tool-enforced loader boundary unchanged. The full design, including the expected
failure modes (staleness under architecture change, evaluation cost, contamination, and knowing when
not to search data), is in [`docs/aibuildai-datamaster-integration-v2.md`](docs/aibuildai-datamaster-integration-v2.md)
and the authoritative build target in [`docs/final-unified-system-plan.md`](docs/final-unified-system-plan.md).

## Repository map

| Path | Contents |
|---|---|
| `docs/` | The integration design, the benchmark plan, the preregistration, the claim ledger, and the scheduler and state contracts. |
| `benchmarks/jsmb_v1/` | The JSMB-8 benchmark: frozen tasks, system definitions, preregistration, protocol amendments and invalidations, provenance, and the evidence manifest. |
| `src/` | Implementation: the score-lattice runner, the released-DataMaster integration, the open model emitter, the budget gateway, the durable dispatcher, and the analysis. |
| `tests/` | The test suite (`pytest -q`). |
| `configs/`, `environment/`, `scripts/` | Grid specifications, pinned CPU dependencies, and supporting scripts. |

## The JSMB-8 benchmark

JSMB-8 is a small, official-task benchmark: eight MLE-Bench Lite competitions, three agent seeds each,
and five arms per task.

| Arm | Definition |
|---|---|
| Baseline | The released initial pipeline, unchanged. |
| A-open | An open, paper-faithful model emitter. The public AIBuildAI binary produced no candidate through the provider gateway, which is recorded as its own result rather than substituted. |
| D | The released DataMaster data search over the A-open candidate. |
| Sequential | A model sweep followed by a data sweep on the best model. |
| Joint | The interaction-aware joint scheduler. |

The benchmark runs the real released DataMaster tree through its own loader boundary. It is
preregistered with explicit claim gates, and its numbers are never placed on the same axis as the
parent papers' 63.1, 68.18, or 70.7 percent aggregates.

## Status and findings

This is a mechanism-screening study, and the results are reported as measured, including where they
go against the design.

- **Additivity held.** On a controlled score-matrix grid, descriptive R-squared 0.979 and
  leave-one-out 0.916. This is the assumption the affordability argument depends on.
- **Cheap-anchor transfer did not hold** on the test task: the correlation between anchor deltas and
  candidate deltas was negative. The exchange rate must be calibrated per task rather than assumed,
  and the anchor must share the candidate's feature representation.
- **The JSMB-8 campaign ran to completion**, all 24 task-seed blocks terminal on CPU. A cell-by-cell
  audit found that the cross-arm comparison is not yet reliable, so it is not reported: valid data
  states that beat the baseline were lost to a composition fault, and valid metrics were discarded by
  a metric-format mismatch. The failures are in the evaluation seam, not in the search. The
  load-bearing interface of this integration is the faithful, score-blind evaluation of typed
  `(algorithm, data)` cells across the released boundary, which is the current focus.
- **Two campaign launches were invalidated by the preregistration protocol** rather than reported,
  and both are kept as dated records in `benchmarks/jsmb_v1/protocol/`.

## Reproducing

Python 3.10, with the pinned CPU dependencies:

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r environment/requirements-cpu.txt
.venv/bin/python -m pytest -q
```

Raw competition data, model artifacts, API credentials, and reference clones are not committed;
their identities are pinned by hash in `benchmarks/jsmb_v1/` and `docs/research-claim-ledger.md`.

## Scope and honesty

This study can support or reject specific structural assumptions and demonstrate a reproducible
integration harness. It does not modify AIBuildAI's compiled engine, reproduce the parent papers'
full task suites, or claim benchmark superiority. Every professor-facing number is traceable to a
pinned source or a measured artifact, and failed and censored runs remain in the denominator.

## Primary sources

- AIBuildAI v1, arXiv 2604.14455; AIBuildAI-2, arXiv 2605.27873.
- DataMaster, arXiv 2605.10906.
- ML-Master 2.0, arXiv 2601.10402; AIRA-dojo, arXiv 2507.02554; RD-Agent(Q), arXiv 2505.15155.

Pinned reference commits and every verified claim are recorded in
[`docs/research-claim-ledger.md`](docs/research-claim-ledger.md).
