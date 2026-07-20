#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 FAMILY TASK_ID AGENT_SEED" >&2
  echo "families: aopen | datamaster | valuation" >&2
  exit 2
fi

FAMILY=$1
TASK_ID=$2
AGENT_SEED=$3
PROJECT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON="$PROJECT_DIR/.venv/bin/python"
ENV_FILE=${JSMB_ENV_FILE:-"$PROJECT_DIR/../.env"}
export SARVAM_BUDGET_CONFIG="$PROJECT_DIR/configs/jsmb_sarvam_budget_profiles.json"

if [[ ! -x "$PYTHON" ]]; then
  echo "missing project Python: $PYTHON" >&2
  exit 1
fi
if [[ ! -f "$ENV_FILE" ]]; then
  echo "missing private environment file: $ENV_FILE" >&2
  exit 1
fi

# shellcheck disable=SC1090
set -a
source "$ENV_FILE"
set +a
if [[ -z ${SARVAM_API_KEY:-} ]]; then
  echo "SARVAM_API_KEY is absent from the private environment file" >&2
  exit 1
fi
export SARVAM_KEY_ROTATED_AFTER_2026_07_10=YES

profile_record=$(
  "$PYTHON" - "$FAMILY" "$TASK_ID" "$AGENT_SEED" "$SARVAM_BUDGET_CONFIG" <<'PY'
import json
import sys
from pathlib import Path

from src.jsmb_budget_profiles import load_budget_config, profile_id

family, task_id, raw_seed, path = sys.argv[1:]
seed = int(raw_seed)
config = load_budget_config(Path(path))
identifier = profile_id(family, task_id, seed)
record = config["profiles"][identifier]
print(
    "\t".join(
        [
            identifier,
            str(record["max_attempts"]),
            str(record["max_inr"]),
            str(record["max_completion_tokens"]),
        ]
    )
)
PY
)
IFS=$'\t' read -r PROFILE_ID MAX_ATTEMPTS MAX_INR MAX_COMPLETION_TOKENS <<<"$profile_record"

exec "$PROJECT_DIR/scripts/start_aibuildai_gateway.sh" \
  "$PROFILE_ID" \
  "$MAX_ATTEMPTS" \
  "$MAX_INR" \
  "$MAX_COMPLETION_TOKENS"
