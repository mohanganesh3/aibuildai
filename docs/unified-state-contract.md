# Unified state and shared-memory contract

Status: implemented before any measured model cell or real Sarvam request.

The external coordinator does not pass mutable folders between AIBuildAI, DataMaster, and the judge.
It exchanges five versioned, content-addressed object types:

1. `AlgorithmState` — an AIBuildAI/classical model artifact and its capabilities.
2. `DatasetManifest` — source, license, version, schema, content, provenance, and approval hashes.
3. `DataState` — one baseline/red/black/in-place loader state and its dataset ancestry.
4. `EdgeProposal` — a typed model, data, or interaction action with predicted gain/cost.
5. `CellObservation` — immutable judge result, OOF/result hashes, metric, status, and resource costs.

Model edges must change only the algorithm ID. Data edges must change only the data ID. Interaction
edges evaluate an existing pairing. The store refuses a child before its parents, an observation
before both states, or an external data state whose dataset manifest lacks a separate approval hash.

Objects are written atomically and never overwritten. Registration events form a canonical-JSON
SHA-256 chain under an OS file lock. A crash after object publication but before event append leaves
an ignored orphan; rerunning the same registration safely appends it. Re-registering an existing
byte-identical object is idempotent. Changed object bytes, duplicate events, broken sequence/hash
links, missing referenced objects, non-finite values, negative costs, and secret-shaped metadata are
hard failures.

`src/bootstrap_unified_memory.py` converts the frozen grid into the first lattice: one canonical
dataset manifest, five algorithm states, four in-place data states, and the legal `A + D - 1` cross.
External columns remain absent until the independent rules/license gate is approved.
