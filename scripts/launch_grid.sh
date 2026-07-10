#!/usr/bin/env bash
set -euo pipefail

# Five workers use 20 physical cores / 40 logical CPUs and leave cores 20-23
# (logical CPUs 20-23,44-47) free for other users. The affinity groups reflect
# the observed iiitsgpu topology; verify it before every full launch.
scope="${1:-primary}"
workers="${PILOT_WORKERS:-5}"
threads="${PILOT_THREADS:-8}"

if [[ "${scope}" != "primary" && "${scope}" != "all" && "${scope}" != "external" ]]; then
  echo "scope must be primary, all, or external" >&2
  exit 2
fi
if [[ "${workers}" -lt 1 || "${workers}" -gt 5 ]]; then
  echo "PILOT_WORKERS must be between 1 and 5" >&2
  exit 2
fi
if [[ "${threads}" != "8" ]]; then
  echo "the preregistered launcher requires PILOT_THREADS=8" >&2
  exit 2
fi

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${project_root}/.venv/bin/python"
if [[ ! -x "${python_bin}" ]]; then
  echo "missing ${python_bin}; build the frozen environment first" >&2
  exit 2
fi

affinity=(
  "0,2,4,6,24,26,28,30"
  "8,10,12,14,32,34,36,38"
  "1,3,5,7,25,27,29,31"
  "9,11,13,15,33,35,37,39"
  "16,17,18,19,40,41,42,43"
)

mkdir -p "${project_root}/out/logs"
cd "${project_root}"

for ((index = 0; index < workers; index++)); do
  session="pilot_${scope}_${index}"
  if tmux has-session -t "${session}" 2>/dev/null; then
    echo "refusing to replace existing tmux session ${session}" >&2
    exit 3
  fi
  command=(
    taskset -c "${affinity[$index]}"
    env
    OMP_NUM_THREADS=8
    OPENBLAS_NUM_THREADS=8
    MKL_NUM_THREADS=8
    NUMEXPR_NUM_THREADS=8
    TOKENIZERS_PARALLELISM=false
    "${python_bin}" src/run_grid.py
    --spec configs/grid_spec_spooky.yaml
    --shard "${index}/${workers}"
    --threads 8
    --column-scope "${scope}"
  )
  quoted=""
  printf -v quoted '%q ' "${command[@]}"
  log="out/logs/${session}.log"
  if [[ "${PILOT_DRY_RUN:-0}" == "1" ]]; then
    echo "${session}: ${quoted}> ${log} 2>&1"
  else
    tmux new-session -d -s "${session}" "${quoted}> ${log} 2>&1"
    echo "started ${session} on CPUs ${affinity[$index]} (log: ${log})"
  fi
done
