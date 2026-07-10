# Executable AIBuildAI–DataMaster integration contract

Status: implemented and mock-verified before real-data measurement.

## What is integrated

The pilot does not pretend to patch AIBuildAI's private compiled engine. It connects genuine product
artifacts to DataMaster's released fixed-algorithm boundary through two small, hash-pinned interfaces:

1. An AIBuildAI-produced algorithm is normalized to a Python module exposing
   `build_model(seed, threads)`. The factory must return a fresh estimator with `fit` and
   `predict_proba`; it never reads data itself.
2. A DataMaster-produced loader is normalized to a Python module exposing
   `transform_training_rows(rows, rng)`. It receives only the current fold's training rows and may
   return original or provenance-linked synthetic rows; it never receives validation rows or an
   estimator.

The score-lattice runner owns folds, identities, metrics, and evaluation. Therefore the before cell
is `(AIBuildAI candidate, D0)` and the after cells are the same candidate hash paired with admitted
DataMaster data states. No result is called “after” if the algorithm hash differs.

## Enforcement

`src/integration_contract.py` parses each plugin before execution and rejects:

- a hash mismatch;
- top-level executable statements, nonliteral defaults, decorators, relative/unapproved imports,
  dunder access, dynamic evaluation, file I/O, subprocesses, sockets, or HTTP calls;
- any model import or fit/predict operation in a loader plugin;
- label changes to original rows, unknown/validation ancestry, duplicate IDs, external rows, an
  output larger than the frozen multiplier, or nondeterminism under the same data seed.

The runner invokes the loader after fold selection, reruns it twice to prove determinism, then applies
the ordinary ancestry assertions. It creates the estimator fresh afterward. Cell metadata records
`aibuildai_algorithm` and `datamaster_loader` SHA-256 values alongside the execution-spec, folds,
source, data-state, and OOF hashes.

This is defense in depth around DataMaster's own released separation. The pinned source audit in
`docs/evidence/datamaster_reference_contract.json` proves by AST inspection that both `write_code`
and `fix_code` write only the variable `dataloader_path`. It also pins the released assembly helper,
which concatenates base loader, mutable loader, and read-only algorithm template. Evidence manifest
SHA-256: `ccc56a08812c8d9fb806252c9a626f5b68b149777e6400912e829ebafdae3be0`.

## Artifact workflow

Freeze an AIBuildAI candidate:

```bash
.venv/bin/python src/datamaster_adapter.py freeze-algorithm \
  --plugin path/to/aibuildai_candidate.py \
  --output out/integration/aibuildai_candidate.manifest.json
```

Audit an unmodified DataMaster separated node. This proves separation but does not yet admit arbitrary
`MyDataLoader` code to the runner:

```bash
.venv/bin/python src/datamaster_adapter.py audit-separated \
  --frozen-template path/to/frozen_template.py \
  --node-template path/to/code_NODE_template.py \
  --loader path/to/code_NODE_dataloader.py \
  --output out/integration/datamaster_node.audit.json
```

After translating/reviewing the loader into the five-field pure transform contract, freeze it while
binding it to the candidate algorithm hash:

```bash
.venv/bin/python src/datamaster_adapter.py freeze-loader \
  --plugin path/to/datamaster_loader_plugin.py \
  --upstream-loader path/to/code_NODE_dataloader.py \
  --algorithm-sha256 ALGORITHM_SHA256 \
  --output out/integration/datamaster_loader.manifest.json
```

The exact SHA values are copied into an amended grid spec before any affected cell runs. Changing
either file invalidates the execution hash and is a hard failure, not a new version under the same
result name.

## Honest limitation

The normalization step is an external adapter around the public binaries/repository, not an in-engine
merge and not a reproduction of DataMaster's full 75-task benchmark. Product version, login state,
provider/gateway, attempt budget, artifacts accepted/rejected, and every manual translation are
reported. A future maintainer-owned integration can replace the adapter without changing the measured
fixed-row/fixed-column contract.
