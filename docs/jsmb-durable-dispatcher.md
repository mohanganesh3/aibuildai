# Durable JSMB remote dispatcher

`src.jsmb_dispatch` is the only supported launcher for long JSMB runs on the
GPU server. Production uses a transient `systemd --user` service backed by
the server's linger-enabled user manager. A new-session supervisor is the
tested portability fallback. Closing SSH, the terminal, or the launching
shell therefore does not terminate the scientific process.

The dispatcher enforces one immutable contract:

- no more than three simultaneous worker leases;
- eight disjoint logical CPUs per worker on Linux, plus
  `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=NUMEXPR_NUM_THREADS=8`;
- 32 GiB per job through both the systemd cgroup and child address-space
  ceiling; production units use `CPUQuota=800%`, `MemoryMax=32GiB`, and
  `Restart=no`;
- CPU jobs receive an empty `CUDA_VISIBLE_DEVICES`;
- GPU jobs may lease only physical GPU 2 or 3, hold an exclusive `flock`, run
  a score-blind `nvidia-smi` identity/process check, and expose exactly that
  physical device through `CUDA_VISIBLE_DEVICES`;
- private values are parsed only inside the child by
  `scripts/run_with_private_env.py`; submitted argv and JSON never contain a
  credential value, and child logs are exact-value and credential-shape
  redacted;
- invocation, dispatch, start, PID, GPU-availability, heartbeat, exit, stale,
  and stop receipts remain under the dispatch root. Previous failed attempts
  are never deleted when an invocation resumes.

This is operational durability, not scientific authorization. Run data and
protocol preflight before submitting measured jobs.

## Remote layout

Use one root for the entire campaign so every process competes for the same
three worker locks and the same two GPU locks:

```text
/home/mohanganesh/aibuildai/pilot/out/jsmb_dispatch_v1/
  locks/worker-{0,1,2}.lock
  locks/gpu-{2,3}.lock
  jobs/<job-id>/invocation.json
  jobs/<job-id>/attempts/0001/{dispatch,start,pid,heartbeat,exit,status}.json
  jobs/<job-id>/attempts/0001/{stdout,stderr,dispatcher}.log
```

Never create a separate dispatch root for a parallel worker: doing so would
bypass global resource exclusion.

## Launch examples

All examples use direct argv after `--`; no shell command string is accepted.
The private file path is recorded, but its values are not read by the launcher
or persisted in receipts.

One live Track-A block on reserved physical GPU 2:

```bash
cd /home/mohanganesh/aibuildai/pilot
.venv/bin/python -m src.jsmb_dispatch \
  --root out/jsmb_dispatch_v1 launch \
  --job-id track-a-spooky-s0-gpu2 \
  --cwd /home/mohanganesh/aibuildai/pilot \
  --env-file /home/mohanganesh/aibuildai/.env \
  --allow-private SARVAM_API_KEY --require-private SARVAM_API_KEY \
  --backend systemd --gpu 2 -- \
  .venv/bin/python -m src.jsmb_track_a_production run-block \
  --project-root /home/mohanganesh/aibuildai/pilot \
  --data-root /home/mohanganesh/aibuildai/jsmb_data \
  --output-root /home/mohanganesh/aibuildai/pilot/out/jsmb_track_a_v1 \
  --environment-sha256 ENVIRONMENT_SHA256 \
  --dependencies-sha256 DEPENDENCIES_SHA256 \
  --threads 8 --max-processes 1 --gpu-device 2 \
  --task-id spooky-author-identification --agent-seed 0
```

Use an independent job id with `--gpu 3` and `--gpu-device 3` for the second
GPU. Keep both values equal so the inner released-baseline subprocess cannot
change physical-device ownership.

For the full CPU Track-A campaign, submit exactly three durable `run-worker`
jobs. Each job owns one dispatcher lease and executes its stable eight-block
shard sequentially; it does not create nested worker processes. All three
commands must use the same output, ledger, snapshot, smoke receipt, hashes,
budget, and gateway base port. Only `WORKER_ID` and the immutable job id differ:

```bash
cd /home/mohanganesh/aibuildai/pilot
for WORKER_ID in 0 1 2; do
  .venv/bin/python -m src.jsmb_dispatch \
    --root /var/tmp/mohanganesh_jsmb/dispatch/jsmb_dispatch_v3 launch \
    --job-id "track-a-cpu-v13-worker-${WORKER_ID}" \
    --cwd /home/mohanganesh/aibuildai/pilot \
    --env-file /home/mohanganesh/aibuildai/.env \
    --allow-private SARVAM_API_KEY --require-private SARVAM_API_KEY \
    --backend systemd --gpu cpu -- \
    .venv/bin/python -m src.jsmb_track_a_production run-worker \
    --worker-id "${WORKER_ID}" --threads 8 --max-processes 1 \
    --project-root /home/mohanganesh/aibuildai/pilot \
    --data-root /home/mohanganesh/aibuildai/jsmb_data \
    --output-root /home/mohanganesh/aibuildai/pilot/out/jsmb_track_a_cpu_v13 \
    --reference-dir /home/mohanganesh/aibuildai/pilot/references/DataMaster \
    --budget-config /home/mohanganesh/aibuildai/pilot/configs/jsmb_sarvam_budget_profiles.json \
    --ledger-dir /home/mohanganesh/aibuildai/pilot/gateway/ledger_v20 \
    --snapshot-dir /home/mohanganesh/aibuildai/pilot/out/jsmb_execution_snapshot_v20 \
    --environment-sha256 ENVIRONMENT_SHA256 \
    --dependencies-sha256 DEPENDENCIES_SHA256 \
    --datamaster-control-smoke-receipt DATAMASTER_SMOKE_RECEIPT \
    --expected-datamaster-control-smoke-receipt-file-sha256 DATAMASTER_SMOKE_FILE_SHA256
done
```

Do not place Track A `run-all` inside one dispatcher job: its three child
processes would share a single eight-CPU/32-GiB lease and the cgroup would no
longer describe the resources consumed by each physical worker. Re-running a
`run-worker` job revalidates the shared campaign and skips both completed and
scientifically failed terminal blocks; failures remain in the denominator. A
nonblocking shard lock also rejects two different job ids that try to claim
the same worker id concurrently, while the other two shards remain independent.

Track-B is CPU-native. Submit `run-worker`, not `run-all`, so each dispatcher
lease represents exactly one eight-thread physical worker:

```bash
.venv/bin/python -m src.jsmb_dispatch \
  --root out/jsmb_dispatch_v1 launch \
  --job-id track-b-worker-0 \
  --cwd /home/mohanganesh/aibuildai/pilot \
  --env-file /home/mohanganesh/aibuildai/.env \
  --backend systemd --gpu cpu -- \
  .venv/bin/python -m src.jsmb_track_b_production \
  --config configs/jsmb_track_b_production.json run-worker --worker-id 0
```

## Status, resume, and stop

These operations are idempotent:

```bash
.venv/bin/python -m src.jsmb_dispatch \
  --root out/jsmb_dispatch_v1 status --job-id track-a-spooky-s0-gpu2
.venv/bin/python -m src.jsmb_dispatch \
  --root out/jsmb_dispatch_v1 list
.venv/bin/python -m src.jsmb_dispatch \
  --root out/jsmb_dispatch_v1 resume --job-id track-a-spooky-s0-gpu2
.venv/bin/python -m src.jsmb_dispatch \
  --root out/jsmb_dispatch_v1 stop \
  --job-id track-a-spooky-s0-gpu2 --grace-seconds 30
```

For a live unit, the content-free service log is also available without
exposing private values:

```bash
journalctl --user-unit jsmb-INVOCATIONPREFIX-a0001.service --follow
```

Use the exact `journal_unit` from `dispatch.json`; do not guess it for an
evidence record.

Submitting the same job id with byte-identical arguments returns its current
attempt and never creates a duplicate. A changed command, resource request,
working directory, or private-variable policy under the same job id is
rejected. `resume` starts the same immutable invocation only after a failed,
stopped, or stale attempt; a completed invocation is never replayed. `stop`
writes a request receipt, sends `SIGTERM` to the detached process group, and
uses `SIGKILL` only after the recorded grace period.

Inspect `exit.json` before interpreting results. A nonzero child exit remains
a failed scientific denominator even if a later operational resume succeeds.
