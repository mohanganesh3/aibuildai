# JSMB-8

JSMB-8 is the preregistered, locally graded micro-benchmark for the open
AIBuildAI-style (`A-open`) × released-DataMaster integration. It deliberately
separates product identity from mechanism identity: `A-open` is not the official
AIBuildAI binary, and compatibility fallbacks are not called released DataMaster.

The authoritative execution path is:

```text
task -> generated model candidates + released DataMaster states
     -> typed lattice -> U3 scheduler -> public judge
     -> closed submission -> isolated private grader -> evidence package
```

## Frozen protocol

- Eight outcome-independent MLE-Bench Lite tasks are defined in
  `protocol/tasks.json`; Spooky is development-overlap and seven tasks are
  confirmatory.
- Five matched arms (`B0`, `M`, `D`, `SEQ`, `JOINT`) and frozen agent seeds
  `[0, 1, 2]` give
  a Track A denominator of 120, including failures and censored runs.
- Track B freezes four tasks, 5 × 8 × 3 cells per task, and equal 16/40-cell
  policy budgets. Exhaustive outcomes remain hidden until Track A closes.
- The official MLE-Bench v1 grader is pinned at commit
  `507f92e1138bb6e40dac5c6ee7a6758e6424bf97`.
- Rules and public-split hashes are intentionally `null` in the frame. A task
  cannot execute until staging materializes both hashes into a content-addressed
  `TaskSpec`; this prevents fabricated placeholder digests.

## Immutable records

`jsmb.models` defines seven frozen, content-addressed records: `TaskSpec`,
`AlgorithmManifest`, `DataStateManifest`, `CellObservation`, `ClosedRun`,
`GradeRecord`, and `ClaimRecord`. Nested mappings are read-only. Every ID is the
SHA-256 of canonical JSON content.

`AppendOnlyJSONL` stores homogeneous records in a locked SHA-256 chain. It
rejects duplicate IDs, partial lines, non-canonical bytes, secret-shaped values,
wrong record types, and any prior-byte modification.

## Evidence verification

Run from the repository root:

```bash
python -m benchmarks.jsmb_v1.jsmb.cli smoke
python -m benchmarks.jsmb_v1.jsmb.cli verify --root benchmarks/jsmb_v1
python -m benchmarks.jsmb_v1.jsmb.cli verify --root benchmarks/jsmb_v1 --complete
```

Before a measured campaign, freeze the exact execution environment and
dependency identities (the command reads no `.env` file):

```bash
python -m src.jsmb_environment freeze \
  --output-dir benchmarks/jsmb_v1/provenance \
  --project-root . \
  --datamaster-reference references/DataMaster \
  --mlebench-reference references/MLE-Bench-official \
  --aibuildai-reference references/AI-Build-AI \
  --threads 8
```

On a GPU campaign, add the score-blind-approved `--gpu-device` value. Every
`ClosedRun` must bind the exact-byte hashes emitted by this command. The
released-B0 score-blind preflight is written beneath
`provenance/released_b0_preflight/`; it hashes the assembled released program,
public layout, imports, offline model weights, and CPU/CUDA compatibility
without training, grading, or allowing network access.

The ordinary verifier validates the frozen protocol, content manifest, evidence
root, managed-file coverage, secret/private-label scans, source decisions, and
claim hashes. `--complete` additionally requires all result ledgers and proves
that exactly 120 Track A outcomes—including failures—remain in the denominator.
It cannot pass until all eight rule and public-split hashes are materialized,
the `[task, arm, agent_seed]` run and cost frames are complete, every failed or
censored run has a matching failure record, all 120 private grades are in the
append-only grade ledger, all 120 attempts have content-addressed `ClosedRun`
records, the execution/dependency hashes resolve to canonical provenance
snapshots, all eight released-B0 preflight receipts are intact, and all 480
Track B cells cover the frozen lattice. Every successful
JOINT run must reference an `A-open` algorithm manifest and a released-DataMaster
state bound to the same code hash. One resolved evidence-backed claim must exist
for every preregistered claim gate.
Zero-byte files, sentinel text, empty-content hashes, and repeated-character
placeholder digests are rejected from a completed package.

The final experiment writes only package-relative artifacts beneath `results/`,
`provenance/`, `submissions/`, `figures/`, and `evidence/`. Numerical figures must
be deterministic outputs from result files. Concept art is not numerical
evidence and must be labeled accordingly.
