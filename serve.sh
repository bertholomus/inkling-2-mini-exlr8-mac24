#!/usr/bin/env bash
# Engine: bertholomus/tessera inkling2-mac24-v2 @ 8d12f587 (see README). Set TESSERAX to the built binary.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-./inkling-2-mini-exlr8-bit225}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8100}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-inkling-2-mini}"
TESSERAX="${TESSERAX:-tesserax}"
USE_DRAFT="${USE_DRAFT:-1}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir)   MODEL_DIR="$2"; shift 2 ;;
    --host)        HOST="$2"; shift 2 ;;
    --port)        PORT="$2"; shift 2 ;;
    --no-draft)    USE_DRAFT=0; shift ;;
    *)             echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

ARGS=(
  --model "$MODEL_DIR"
  serve
  --host "$HOST"
  --port "$PORT"
  --served-model-name "$SERVED_MODEL_NAME"
  --head-dtype q4_0
  --kv-dtype fp8
  --max-model-len 262144
  --kv-cache-tokens 262144
  --slots 4
  --max-batch-rows 512
  --reuse-prefix
  --shape lanes_metal:mrow_simds=2
  --shape lanes_metal:wide_simds=4
)

if [[ "$USE_DRAFT" == "1" ]]; then
  ARGS+=(--draft "$MODEL_DIR" --spec-adaptive)
fi

exec "$TESSERAX" "${ARGS[@]}"
