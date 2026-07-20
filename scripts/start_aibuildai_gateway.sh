#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "usage: $0 PROFILE_ID MAX_ATTEMPTS MAX_INR MAX_COMPLETION_TOKENS" >&2
  exit 2
fi

PROFILE_ID=$1
MAX_ATTEMPTS=$2
MAX_INR=$3
MAX_COMPLETION_TOKENS=$4
PROJECT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON="$PROJECT_DIR/.gateway-venv/bin/python"
LITELLM="$PROJECT_DIR/.gateway-venv/bin/litellm"
RUNTIME_DIR=${AIBUILDAI_GATEWAY_RUNTIME_DIR:-"$PROJECT_DIR/gateway/runtime"}
LOG_DIR="$PROJECT_DIR/gateway/logs"
LEDGER_DIR=${AIBUILDAI_GATEWAY_LEDGER_DIR:-"$PROJECT_DIR/gateway/ledger"}
BUDGET_PORT=${BUDGET_PROXY_PORT:-18081}
LITELLM_PORT=${AIBUILDAI_GATEWAY_PORT:-18080}
UPSTREAM_BASE=${SARVAM_UPSTREAM_BASE:-https://api.sarvam.ai/v1}
PILOT_BUDGET_CONFIG=${SARVAM_BUDGET_CONFIG:-"$PROJECT_DIR/configs/sarvam_budget_profiles.json"}
PILOT_BUDGET_ARGS=()

if [[ ! -x "$PYTHON" || ! -x "$LITELLM" ]]; then
  echo "missing .gateway-venv; install gateway/requirements.txt first" >&2
  exit 1
fi
if [[ -z ${SARVAM_API_KEY:-} ]]; then
  echo "SARVAM_API_KEY is not set; no process started" >&2
  exit 1
fi

case "$UPSTREAM_BASE" in
  https://api.sarvam.ai/v1|https://api.sarvam.ai/v1/)
    if [[ ${SARVAM_KEY_ROTATED_AFTER_2026_07_10:-} != YES ]]; then
      echo "refusing live start: rotate the exposed key, then set SARVAM_KEY_ROTATED_AFTER_2026_07_10=YES" >&2
      exit 1
    fi
    PILOT_BUDGET_ARGS=(
      --pilot-budget-config "$PILOT_BUDGET_CONFIG"
      --pilot-ledger-dir "$LEDGER_DIR"
    )
    ;;
  http://127.0.0.1:*|http://localhost:*)
    if [[ ${GATEWAY_ALLOW_MOCK:-} != YES ]]; then
      echo "localhost mock upstream requires GATEWAY_ALLOW_MOCK=YES" >&2
      exit 1
    fi
    ;;
  *)
    echo "upstream must be the official Sarvam endpoint or an explicitly enabled localhost mock" >&2
    exit 1
    ;;
esac

umask 077
mkdir -p "$RUNTIME_DIR" "$LOG_DIR" "$LEDGER_DIR"
chmod 700 "$RUNTIME_DIR" "$LOG_DIR" "$LEDGER_DIR"

for pid_file in "$RUNTIME_DIR/budget-forwarder.pid" "$RUNTIME_DIR/litellm.pid"; do
  if [[ -s "$pid_file" ]] && kill -0 "$(<"$pid_file")" 2>/dev/null; then
    echo "gateway process already running according to $pid_file" >&2
    exit 1
  fi
done

"$PYTHON" - "$BUDGET_PORT" "$LITELLM_PORT" <<'PY'
import socket
import sys

for raw in sys.argv[1:]:
    port = int(raw)
    with socket.socket() as sock:
        sock.settimeout(0.25)
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise SystemExit(f"localhost port {port} is already accepting connections")
PY

GATEWAY_MASTER_KEY=${GATEWAY_MASTER_KEY:-"sk-local-$("$PYTHON" -c 'import secrets; print(secrets.token_urlsafe(32))')"}
BUDGET_PROXY_LOCAL_KEY=${BUDGET_PROXY_LOCAL_KEY:-"sk-budget-$("$PYTHON" -c 'import secrets; print(secrets.token_urlsafe(32))')"}
export GATEWAY_MASTER_KEY BUDGET_PROXY_LOCAL_KEY

RUNTIME_ENV="$RUNTIME_DIR/runtime.env"
DATA_AGENT_RUNTIME_ENV="$RUNTIME_DIR/data-agent.env"
export RUNTIME_ENV DATA_AGENT_RUNTIME_ENV LITELLM_PORT BUDGET_PORT PROFILE_ID
"$PYTHON" - <<'PY'
import os
import shlex
from pathlib import Path

path = Path(os.environ["RUNTIME_ENV"])
values = {
    "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{os.environ['LITELLM_PORT']}",
    "ANTHROPIC_API_KEY": os.environ["GATEWAY_MASTER_KEY"],
}
path.write_text("".join(f"export {key}={shlex.quote(value)}\n" for key, value in values.items()))
path.chmod(0o600)

data_path = Path(os.environ["DATA_AGENT_RUNTIME_ENV"])
data_values = {
    "DATA_AGENT_BASE_URL": f"http://127.0.0.1:{os.environ['BUDGET_PORT']}/v1",
    "DATA_AGENT_API_KEY": os.environ["BUDGET_PROXY_LOCAL_KEY"],
    "LLM_BASE_URL": f"http://127.0.0.1:{os.environ['BUDGET_PORT']}/v1",
    "LLM_API_KEY": os.environ["BUDGET_PROXY_LOCAL_KEY"],
    "LLM_MODEL": "sarvam-105b",
    "LLM_BUDGET_PROFILE_ID": os.environ["PROFILE_ID"],
    "DATA_AGENT_BUDGET_PROFILE_ID": os.environ["PROFILE_ID"],
}
data_path.write_text(
    "".join(f"export {key}={shlex.quote(value)}\n" for key, value in data_values.items())
)
data_path.chmod(0o600)
PY

BUDGET_LOG="$LOG_DIR/budget-forwarder-$PROFILE_ID.log"
LITELLM_LOG_FILE="$LOG_DIR/litellm-$PROFILE_ID.log"
LEDGER="$LEDGER_DIR/$PROFILE_ID.json"
BUDGET_PID_FILE="$RUNTIME_DIR/budget-forwarder.pid"
LITELLM_PID_FILE="$RUNTIME_DIR/litellm.pid"

budget_pid=""
litellm_pid=""
cleanup_failed_start() {
  if [[ -n "$litellm_pid" ]]; then kill "$litellm_pid" 2>/dev/null || true; fi
  if [[ -n "$budget_pid" ]]; then kill "$budget_pid" 2>/dev/null || true; fi
  rm -f "$BUDGET_PID_FILE" "$LITELLM_PID_FILE" "$RUNTIME_ENV" "$DATA_AGENT_RUNTIME_ENV"
}
trap cleanup_failed_start ERR INT TERM

nohup "$PYTHON" "$PROJECT_DIR/gateway/budget_forwarder.py" \
  --host 127.0.0.1 \
  --port "$BUDGET_PORT" \
  --profile-id "$PROFILE_ID" \
  --max-attempts "$MAX_ATTEMPTS" \
  --max-inr "$MAX_INR" \
  --max-completion-tokens "$MAX_COMPLETION_TOKENS" \
  --ledger "$LEDGER" \
  --upstream-base "$UPSTREAM_BASE" \
  "${PILOT_BUDGET_ARGS[@]}" \
  >"$BUDGET_LOG" 2>&1 </dev/null &
budget_pid=$!
printf '%s\n' "$budget_pid" >"$BUDGET_PID_FILE"

"$PYTHON" - "http://127.0.0.1:$BUDGET_PORT/health" <<'PY'
import sys
import time
import urllib.request

url = sys.argv[1]
for _ in range(100):
    try:
        with urllib.request.urlopen(url, timeout=0.25) as response:
            if response.status == 200:
                break
    except Exception:
        time.sleep(0.1)
else:
    raise SystemExit("budget forwarder did not become healthy")
PY

# Only the already-started budget-forwarder child retains the paid credential.
unset SARVAM_API_KEY
export GATEWAY_UPSTREAM_BASE="http://127.0.0.1:$BUDGET_PORT/v1"
export GATEWAY_UPSTREAM_KEY="$BUDGET_PROXY_LOCAL_KEY"
export LITELLM_USE_CHAT_COMPLETIONS_URL_FOR_ANTHROPIC_MESSAGES=1
export LITELLM_LOG=ERROR
nohup "$LITELLM" \
  --config "$PROJECT_DIR/gateway/litellm_config.yaml" \
  --host 127.0.0.1 \
  --port "$LITELLM_PORT" \
  >"$LITELLM_LOG_FILE" 2>&1 </dev/null &
litellm_pid=$!
printf '%s\n' "$litellm_pid" >"$LITELLM_PID_FILE"

"$PYTHON" - "http://127.0.0.1:$LITELLM_PORT/health/liveliness" <<'PY'
import sys
import time
import urllib.request

url = sys.argv[1]
for _ in range(300):
    try:
        with urllib.request.urlopen(url, timeout=0.25) as response:
            if response.status == 200:
                break
    except Exception:
        time.sleep(0.1)
else:
    raise SystemExit("LiteLLM compatibility gateway did not become healthy")
PY

trap - ERR INT TERM
echo "gateway ready on 127.0.0.1:$LITELLM_PORT"
echo "profile: $PROFILE_ID; ledger: $LEDGER"
echo "source $RUNTIME_ENV before launching AIBuildAI"
echo "source $DATA_AGENT_RUNTIME_ENV before launching the direct OpenAI-format data agent"
