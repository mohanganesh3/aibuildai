#!/usr/bin/env bash
set -euo pipefail

# Four workers use 16 physical cores / 32 logical CPUs and leave 16 logical
# CPUs available on the shared host. Run only after the canonical workers end.
workers="${PILOT_WORKERS:-4}"
threads="${PILOT_THREADS:-8}"

if [[ "${workers}" -lt 1 || "${workers}" -gt 4 ]]; then
  echo "PILOT_WORKERS must be between 1 and 4" >&2
  exit 2
fi
if [[ "${threads}" != "8" ]]; then
  echo "the controlled launcher requires PILOT_THREADS=8" >&2
  exit 2
fi

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${project_root}/.venv/bin/python"
spec="configs/grid_spec_spooky_controlled_bridge.yaml"
if [[ ! -x "${python_bin}" || ! -f "${project_root}/${spec}" ]]; then
  echo "missing frozen Python environment or controlled grid spec" >&2
  exit 2
fi

if [[ "${PILOT_DRY_RUN:-0}" != "1" ]]; then
  while IFS= read -r session; do
    case "${session}" in
      pilot_primary_*|pilot_controlled_*)
        echo "refusing concurrent pilot session ${session}" >&2
        exit 3
        ;;
    esac
  done < <(tmux list-sessions -F '#S' 2>/dev/null || true)
fi

affinity=(
  "0,2,4,6,24,26,28,30"
  "8,10,12,14,32,34,36,38"
  "1,3,5,7,25,27,29,31"
  "9,11,13,15,33,35,37,39"
)

mkdir -p "${project_root}/out/logs"
cd "${project_root}"

for ((index = 0; index < workers; index++)); do
  session="pilot_controlled_${index}"
  command=(
    taskset -c "${affinity[$index]}"
    env
    OMP_NUM_THREADS=8
    OPENBLAS_NUM_THREADS=8
    MKL_NUM_THREADS=8
    NUMEXPR_NUM_THREADS=8
    TOKENIZERS_PARALLELISM=false
    "${python_bin}" src/run_grid.py
    --spec "${spec}"
    --shard "${index}/${workers}"
    --threads 8
    --column-scope primary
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
