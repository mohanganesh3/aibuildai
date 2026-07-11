# AIBuildAI–DataMaster score-lattice pilot

This repository is the executable evidence layer for integrating a DataMaster-style data agent with
AIBuildAI. It measures whether an `(algorithm state, data state)` score matrix can be searched more
cheaply using an anchor model, additive completion, diverse data-state ensembles, and frozen Sarvam
gain/cost priors.

The final “after” system, comparison suite, implementation phases, ₹100 pilot cap, user gates, and
definition of 100% completion are frozen in
[docs/final-unified-system-plan.md](docs/final-unified-system-plan.md). In that authoritative plan,
the one-way AIBuildAI→DataMaster handoff is a sequential baseline; the proposed system is a unified
online scheduler over typed model, data, and interaction edges.

It is a mechanism-screening prototype, not a claim that AIBuildAI's private engine has already been
modified. The current public AIBuildAI release is a compiled subscription product and documents only
Anthropic/DeepSeek providers. The public integration seam we can implement is an external
CLI/artifact adapter; a production in-engine hook requires access from the AIBuildAI maintainers.

## Frozen study

- Primary task: Spooky Author Identification.
- Primary matrix: five fixed algorithm rows × four in-place data states × three model seeds = 60
  cells, with five immutable OOF folds.
- Sensitivity matrix: three same-author Gutenberg states add 45 cells, but only after Mohan personally
  approves the competition-rules gate. It is always labeled noncanonical.
- Planned control: Detecting Insults in Social Commentary, with no external data and a preregistered
  0.005 binary-log-loss equivalence margin. The competition source was unavailable for this run; it
  is reported as not estimable, and synthetic smoke data is never used as scientific evidence.
- LLM: `sarvam-105b`, 30 intended nonbaseline priors, 35 total HTTP attempts maximum. Sarvam sees
  only frozen task/configuration metadata before results exist.
- Compute: CPU-first. The K80 driver is not required for the primary protocol.

The scientific execution details and limitations are in [docs/experiment-protocol.md](docs/experiment-protocol.md),
[docs/preregistration.md](docs/preregistration.md), and
[docs/research-claim-ledger.md](docs/research-claim-ledger.md). The executable fixed-algorithm/
fixed-loader boundary is documented in [docs/integration-contract.md](docs/integration-contract.md).
The immutable object types, task boundaries, and append-only event chain used by the external
coordinator are documented in [docs/unified-state-contract.md](docs/unified-state-contract.md).
The no-oracle PUCT-style formula, stop rules, decision trace, and exact `C0/A/D/SEQ/ALT/U/X`
definitions are frozen in
[docs/unified-scheduler-protocol.md](docs/unified-scheduler-protocol.md).

## Server layout

The canonical project is `/home/mohanganesh/aibuildai/pilot` on `iiitsgpu`. Pinned source audits live
under `references/` on that server:

- AI-Build-AI `7ec8b1df8523989b4bed682d34aa863e4c289ee5`
- DataMaster `bdecba346277bdad43c63e5003d4f9fe13689803`
- EvoMaster `36a52bc6c42a6b9fd710a41c52f3c3bb948b9ac9`

`data/`, `out/`, API credentials, Kaggle credentials, reference clones, and model binaries are never
committed.

## Reproduce

Use Python 3.10 and the CPU pins in `environment/requirements-cpu.txt`:

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r environment/requirements-cpu.txt
.venv/bin/python -m pytest -q
```

Download the canonical Kaggle files only after the account has accepted the competition rules. The
strict private-env wrapper loads only the Kaggle token into the acquisition process and the
acquisition script requests only the whitelisted train/test files:

```bash
.venv/bin/python scripts/run_with_private_env.py \
  --env-file /home/mohanganesh/aibuildai/.env \
  --allow KAGGLE_API_TOKEN --require KAGGLE_API_TOKEN -- \
  .venv/bin/python scripts/acquire_kaggle_data.py --task spooky
```

Register the frozen canonical grid as the initial lattice. This is idempotent and deliberately
defers all external-data states until their separate approval gate passes:

```bash
.venv/bin/python -m src.bootstrap_unified_memory \
  --spec configs/grid_spec_spooky.yaml \
  --source-manifest data/spooky/source_manifest.json \
  --root out/unified_memory/spooky
```

List the smoke cell without running it:

```bash
.venv/bin/python src/run_grid.py --spec configs/grid_spec_spooky.yaml \
  --only-row anchor --only-col D0_baseline --only-seed 0 --list-cells
```

Run the one-cell smoke only after the freeze fields in `docs/preregistration.md` are filled:

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
  .venv/bin/python src/run_grid.py --spec configs/grid_spec_spooky.yaml \
  --only-row anchor --only-col D0_baseline --only-seed 0 --threads 8
.venv/bin/python src/register_grid_cell.py \
  --memory-root out/unified_memory/spooky \
  --spec configs/grid_spec_spooky.yaml \
  --row anchor --col D0_baseline --seed 0
# After a matrix is complete, register it in deterministic spec order:
.venv/bin/python src/register_grid_cell.py \
  --memory-root out/unified_memory/spooky \
  --spec configs/grid_spec_spooky.yaml --all --column-scope primary
```

The importer independently validates the source/fold/spec identities, recomputes the score from the
OOF array, then publishes and registers one immutable judge observation. Re-import is idempotent.
The completed STOP 1 audit is frozen at
`artifacts/frozen/spooky_anchor_d0_seed0_smoke.manifest.json`.

The full launcher is deliberately a separate, reviewable step:

```bash
PILOT_DRY_RUN=1 scripts/launch_grid.sh primary
# Remove PILOT_DRY_RUN only after STOP 1 worker authorization.
```

After the canonical workers finish and validate, the separately labeled controlled bridge uses four
workers and its own frozen spec:

```bash
PILOT_DRY_RUN=1 scripts/launch_controlled_bridge.sh
# Run without PILOT_DRY_RUN only after no pilot_primary_* session remains.
```

## Sarvam isolation

The rotated key is stored outside the repository in the owner-only
`/home/mohanganesh/aibuildai/.env`. Never source that file as shell code. The strict parser injects
only the selected key into the budget-forwarder child and removes other known credentials. Priors
then receive only a temporary localhost credential:

```bash
SARVAM_KEY_ROTATED_AFTER_2026_07_10=YES \
  .venv/bin/python scripts/run_with_private_env.py \
  --env-file /home/mohanganesh/aibuildai/.env \
  --allow SARVAM_API_KEY --require SARVAM_API_KEY -- \
  scripts/start_aibuildai_gateway.sh sarvam-spooky-priors-v1 35 19 300
source gateway/runtime/data-agent.env
.venv/bin/python src/priors_sarvam.py \
  --spec configs/grid_spec_spooky.yaml \
  --profile-id sarvam-spooky-priors-v1
scripts/stop_aibuildai_gateway.sh
unset LLM_BASE_URL LLM_API_KEY LLM_MODEL LLM_BUDGET_PROFILE_ID
```

Priors are collected before measured outcomes. The cache records a frozen prompt hash, status,
sanitized responses, attempt ledger, token usage, and pricing metadata without credentials.
Freeze strictly positive scheduler inputs from that cache before any model cell. Valid non-positive
cost estimates use the predeclared same-row positive-prior median, never a measured cell cost:

```bash
.venv/bin/python -m src.freeze_scheduler_inputs \
  --spec configs/grid_spec_spooky.yaml \
  --priors out/spooky_priors.json \
  --output out/spooky_scheduler_inputs.json
```

For AIBuildAI compatibility calls, use the separate two-hop gateway only after its run-specific
profile has been frozen in the preregistration:

```bash
SARVAM_KEY_ROTATED_AFTER_2026_07_10=YES \
  .venv/bin/python scripts/run_with_private_env.py \
  --env-file /home/mohanganesh/aibuildai/.env \
  --allow SARVAM_API_KEY --require SARVAM_API_KEY -- \
  scripts/start_aibuildai_gateway.sh aibuildai-v1-spooky-candidate-v1 35 21 4096
source gateway/runtime/runtime.env
.venv/bin/python src/run_aibuildai_product.py \
  --data-dir data/spooky \
  --playground-dir out/aibuildai_v1_product
scripts/stop_aibuildai_gateway.sh
unset ANTHROPIC_API_KEY ANTHROPIC_BASE_URL
```

The primary profile is never replayed after a genuine model response. Its measured run exhausted the
35-attempt ceiling without a candidate and remains a failed/censored AIBuildAI-only outcome. The
separately preregistered eight-attempt rescue also emitted no candidate; both ledgers are exhausted
and must not be replayed. The runner now applies the tracked Linux Landlock wrapper by default, but
that safety correction does not authorize another product run.

Downstream data-edge and unified-mechanism tests use
`artifacts/frozen/controlled_bridge_tfidf_lr.py`, whose manifest role is
`controlled_bridge_algorithm`. Reports must keep its scores separate from AIBuildAI product
performance.

The direct OpenAI-format data-agent route uses the same budget forwarder without giving LiteLLM the
paid key:

```bash
SARVAM_KEY_ROTATED_AFTER_2026_07_10=YES \
  .venv/bin/python scripts/run_with_private_env.py \
  --env-file /home/mohanganesh/aibuildai/.env \
  --allow SARVAM_API_KEY --require SARVAM_API_KEY -- \
  scripts/start_aibuildai_gateway.sh datamaster-spooky-loader-v1 1 1 500
source gateway/runtime/data-agent.env
.venv/bin/python src/data_agent_sarvam.py \
  --spec configs/grid_spec_spooky.yaml \
  --algorithm-sha256 ACCEPTED_CANDIDATE_SHA256 \
  --profile-id datamaster-spooky-loader-v1 \
  --cache out/integration/datamaster-spooky-loader-v1.cache.json \
  --plugin-out artifacts/frozen/datamaster_spooky_loader.py \
  --manifest-out artifacts/frozen/datamaster_spooky_loader.manifest.json
scripts/stop_aibuildai_gateway.sh
unset DATA_AGENT_API_KEY DATA_AGENT_BASE_URL
```

This is run under its own one-attempt/INR-1 profile. It selects from a trusted loader catalog, writes
no raw HTTP body, and refuses to retry an incomplete/invalid attempt under the same profile.
That profile has now been consumed by an invalid structured response and must not be rerun; the
failure cache and ledger are retained. The bounded released-tree compatibility run uses its separate
predeclared profile and does not overwrite this result.

The released-tree compatibility path loads the pinned DataMaster UCT implementation and performs one
gated red-node decision plus one trusted black-node decision:

```bash
SARVAM_KEY_ROTATED_AFTER_2026_07_10=YES \
  .venv/bin/python scripts/run_with_private_env.py \
  --env-file /home/mohanganesh/aibuildai/.env \
  --allow SARVAM_API_KEY --require SARVAM_API_KEY -- \
  scripts/start_aibuildai_gateway.sh datamaster-spooky-tree-v1 33 19 3000
source gateway/runtime/data-agent.env
.venv/bin/python src/datamaster_tree_bridge.py \
  --reference-dir references/DataMaster \
  --spec configs/grid_spec_spooky.yaml \
  --algorithm-sha256 928b74e3d0a2c540171ca6b08d9fba9f18664958ecb92145456628dd91d69591 \
  --profile-id datamaster-spooky-tree-v1 \
  --cache out/integration/datamaster-spooky-tree-v1.cache.json \
  --plugin-out artifacts/frozen/datamaster_tree_black_loader.py \
  --manifest-out artifacts/frozen/datamaster_tree_black_loader.manifest.json
scripts/stop_aibuildai_gateway.sh
unset DATA_AGENT_API_KEY DATA_AGENT_BASE_URL
```

The executable protocol is two calls with no retry; the larger profile limit is only an outer
fail-closed ceiling. See `docs/datamaster-tree-compatibility-protocol.md` for the claim boundary.
The profile has now been consumed and must not be replayed: red correctly abstained at the closed
external-data gate, while black selected the trusted `clean_dedup` operation and produced the
admitted `artifacts/frozen/datamaster_tree_black_loader.py` artifact. This is released-tree
compatibility evidence, not a claim that the full DataMaster benchmark was reproduced.

The launcher binds both hops to localhost, disables LiteLLM retries, and refuses the exposed key
unless rotation is explicitly acknowledged. The forwarder admits only `sarvam-105b` chat
completions, forces `reasoning_effort: null`, clamps output tokens to the frozen profile ceiling, and
durably reserves the full 128K
context plus output ceiling before network I/O. Failed or usage-less attempts retain that worst-case
charge. Its ledger stores only hashes, status, token counts, and nano-rupee accounting—not prompts,
responses, headers, tools, or credentials. The exact live-profile allowlist in
`configs/sarvam_budget_profiles.json` enforces both group ceilings and the pilot-wide ₹100 ceiling
under one OS lock; unlisted or mutated live profiles cannot start. The 104-package gateway freeze is
`gateway/remote-pip-freeze.txt` (SHA-256
`9abdacd014e60703775efe009ea1e01bae7b6c632769bb2d4f0fb0a0711cc736`).

## Replay and analysis

Primary results are the defaults:

```bash
.venv/bin/python src/run_matched_systems.py
.venv/bin/python src/replay.py --spec configs/grid_spec_spooky.yaml --n-sim 1000
.venv/bin/python src/analyze.py --spec configs/grid_spec_spooky.yaml
```

These commands refuse incomplete or incompatible matrices. Canonical outputs include
`out/spooky_results.csv`, aligned OOF arrays/sidecars, `out/spooky_replay.csv`,
`out/spooky_figure.png`, `out/spooky_summary.json`, and `out/summary.txt`.

After explicit external approval and completion of all 105 cells, the separately named sensitivity
outputs use `--column-scope all`.

## What the professor-facing comparison reports

- OOF log loss and paired uncertainty intervals;
- additive R², interaction error, leave-one-cell-out error, and cross-completion regret;
- anchor transfer, leave-one-data-state-out error, sign agreement, and CPU exchange rate;
- predeclared data-state versus seed ensemble delta, diversity dividend, and compute;
- random, prior-free UCB1, additive, Sarvam-greedy, and PUCT-style regret-cost curves;
- Sarvam sign/rank/calibration quality, token use, and INR estimate;
- exact hashes, leakage audit, resource use, failures, and the unavailable-control limitation.

Unfavorable outcomes remain in the report. No seeds, cells, metrics, or hypotheses are changed after
measurement.
