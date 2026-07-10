#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RUNTIME_DIR=${AIBUILDAI_GATEWAY_RUNTIME_DIR:-"$PROJECT_DIR/gateway/runtime"}
had_error=0

stop_one() {
  local label=$1
  local pid_file=$2
  local expected=$3
  if [[ ! -s "$pid_file" ]]; then
    return
  fi
  local pid
  pid=$(<"$pid_file")
  if ! [[ "$pid" =~ ^[0-9]+$ ]]; then
    echo "refusing malformed PID in $pid_file" >&2
    had_error=1
    return
  fi
  if ! kill -0 "$pid" 2>/dev/null; then
    rm -f "$pid_file"
    return
  fi
  local command
  command=$(tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null || true)
  if [[ "$command" != *"$expected"* ]]; then
    echo "refusing to stop PID $pid: it is not the tracked $label process" >&2
    had_error=1
    return
  fi
  kill "$pid"
  for _ in {1..100}; do
    if ! kill -0 "$pid" 2>/dev/null; then
      rm -f "$pid_file"
      echo "stopped $label"
      return
    fi
    sleep 0.1
  done
  echo "$label did not stop after SIGTERM; inspect PID $pid" >&2
  had_error=1
}

stop_one "LiteLLM" "$RUNTIME_DIR/litellm.pid" ".gateway-venv/bin/litellm"
stop_one "budget forwarder" "$RUNTIME_DIR/budget-forwarder.pid" "gateway/budget_forwarder.py"

if [[ $had_error -eq 0 ]]; then
  rm -f "$RUNTIME_DIR/runtime.env" "$RUNTIME_DIR/data-agent.env"
fi
exit "$had_error"
