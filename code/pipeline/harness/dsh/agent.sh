#!/usr/bin/env bash
# DeepSeek dsh harness: agent/run / pure both use: agent.sh {prompt_file} {work} {gpu}
set -euo pipefail
PROMPT_FILE="${1:?prompt_file}"
WORK="${2:?work}"
GPU="${3:-0}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
DSH_BIN="${DSH_BIN:-dsh}"
PATCH="${DSH_HEADLESS_PATCH:-$HERE/dsh.headless.patch.yml}"
ENV_FILE="${WHITEBOX_DSH_ENV:-}"
WRAP="$ROOT/shared/blender_wrap"

if [[ "$DSH_BIN" != /* ]]; then
  DSH_BIN="$(command -v "$DSH_BIN" || true)"
fi
if [[ -z "$DSH_BIN" || ! -x "$DSH_BIN" ]]; then
  echo "[dsh/agent] dsh not found (set DSH_BIN)" >&2
  exit 127
fi
if [[ ! -f "$PROMPT_FILE" ]]; then
  echo "[dsh/agent] missing prompt: $PROMPT_FILE" >&2
  exit 2
fi

if [[ -n "$ENV_FILE" && -f "$ENV_FILE" ]]; then
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%%#*}"
    line="$(echo "$line" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
    [[ -z "$line" || "$line" != *=* ]] && continue
    k="${line%%=*}"; v="${line#*=}"
    v="${v%\"}"; v="${v#\"}"; v="${v%\'}"; v="${v#\'}"
    export "$k=$v"
  done < "$ENV_FILE"
fi

if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
  echo "[dsh/agent] DEEPSEEK_API_KEY missing (set WHITEBOX_DSH_ENV)" >&2
  exit 2
fi

export DEEPSEEK_MODEL="${DEEPSEEK_MODEL:-deepseek-flash}"
export CUDA_VISIBLE_DEVICES="$GPU"
export WHITEBOX_GPU="$GPU"
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$WRAP:$(dirname "$DSH_BIN"):${HOME}/.local/bin:${PATH:-}"
export BLENDER="${BLENDER:-$WRAP/blender}"
export BLENDER_BIN="${BLENDER_BIN:-$BLENDER}"
export WHITEBOX_BLENDER_REAL="${WHITEBOX_BLENDER_REAL:-${BLENDER:-blender}}"
export WHITEBOX_CYCLES_GPU_PY="${WHITEBOX_CYCLES_GPU_PY:-$ROOT/agent/tools/cycles_gpu.py}"
export DSH_PERMISSION_MODE="${DSH_PERMISSION_MODE:-danger-full-access}"

# Isolation: never put pipeline agent tools on PATH for pure (caller must not add them).
# Pipeline agent/run puts tools on PATH via the agent env; WORK has no tools/ entry.

echo "[dsh/agent] model=$DEEPSEEK_MODEL work=$WORK gpu=$GPU env=${ENV_FILE:-none} key=${DEEPSEEK_API_KEY:0:12}..." >&2
cd "$WORK"
if [[ -f "$PATCH" ]]; then
  exec "$DSH_BIN" --patch "$PATCH" --profile headless - < "$PROMPT_FILE"
else
  exec "$DSH_BIN" --profile headless - < "$PROMPT_FILE"
fi
