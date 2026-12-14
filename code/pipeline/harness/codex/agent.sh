#!/usr/bin/env bash
# OpenRouter Codex harness: agent.sh {prompt_file} {work} {gpu}
# Reasoning effort: REASONING_EFFORT from env-file (default high). Pins via local inject proxy.
set -euo pipefail
PROMPT_FILE="${1:?prompt_file}"
WORK="${2:?work}"
GPU="${3:-0}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
WRAP="$ROOT/shared/blender_wrap"
ENV_FILE="${WHITEBOX_CODEX_ENV:-}"
MODEL="${CODEX_MODEL:-${OPENROUTER_MODEL:-}}"
PINS="$HERE/provider_pins.json"
PROXY_BASE="${OPENROUTER_PROXY_BASE:-http://127.0.0.1:8787/api/v1}"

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

MODEL="${CODEX_MODEL:-${OPENROUTER_MODEL:-$MODEL}}"
if [[ -z "$MODEL" ]]; then
  echo "[codex/agent] CODEX_MODEL / OPENROUTER_MODEL missing" >&2
  exit 2
fi
if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
  echo "[codex/agent] OPENROUTER_API_KEY missing (set WHITEBOX_CODEX_ENV)" >&2
  exit 2
fi

# Resolve short alias → OpenRouter slug if needed
if [[ -f "$PINS" ]]; then
  SLUG="$(
    ${WB_PYTHON:-python3} - "$PINS" "$MODEL" <<'PY'
import json, sys
pins = json.load(open(sys.argv[1]))
m = sys.argv[2]
models = pins.get("models") or {}
if m in models:
    print(models[m]["slug"]); raise SystemExit
for cfg in models.values():
    if cfg.get("slug") == m:
        print(m); raise SystemExit
print(m)
PY
  )"
  MODEL="$SLUG"
fi

# Start inject proxy (provider.only + optional reasoning on JSON bodies)
bash "$HERE/ensure_proxy.sh"

# After env-file load: medium/low/high (default high for existing slots)
EFFORT="${REASONING_EFFORT:-${OPENROUTER_REASONING_EFFORT:-high}}"

export CUDA_VISIBLE_DEVICES="$GPU"
export WHITEBOX_GPU="$GPU"
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$WRAP:${HOME}/.local/codex-runtime/bin:${HOME}/.local/bin:${PATH:-}"
export BLENDER="${BLENDER:-$WRAP/blender}"
export BLENDER_BIN="${BLENDER_BIN:-$BLENDER}"
export WHITEBOX_BLENDER_REAL="${WHITEBOX_BLENDER_REAL:-${BLENDER:-blender}}"
export WHITEBOX_CYCLES_GPU_PY="${WHITEBOX_CYCLES_GPU_PY:-$ROOT/agent/tools/cycles_gpu.py}"
export OPENAI_API_KEY="${OPENROUTER_API_KEY}"
# Codex talks to local pin proxy; proxy egresses via mihomo → OpenRouter
export OPENAI_BASE_URL="$PROXY_BASE"
export NO_PROXY="${NO_PROXY:-localhost,127.0.0.1,::1}"
export no_proxy="$NO_PROXY"

# Pin metadata for logs / session_id in proxy
export WHITEBOX_MODEL="${WHITEBOX_MODEL:-$MODEL}"

PIN_ONLY="$(
  ${WB_PYTHON:-python3} - "$PINS" "$MODEL" <<'PY'
import json, sys
pins = json.load(open(sys.argv[1]))
m = sys.argv[2]
for k, cfg in (pins.get("models") or {}).items():
    if k == m or cfg.get("slug") == m:
        print(",".join(cfg.get("only") or [])); raise SystemExit
print("")
PY
)"

echo "[codex/agent] model=$MODEL pin=[$PIN_ONLY] effort=$EFFORT proxy=$PROXY_BASE work=$WORK gpu=$GPU env=${ENV_FILE:-none} key=${OPENROUTER_API_KEY:0:12}..." >&2
cd "$WORK"
exec codex exec -m "$MODEL" \
  -c 'model_provider="openrouter"' \
  -c "model_reasoning_effort=\"$EFFORT\"" \
  -c "model_providers.openrouter.base_url=\"$PROXY_BASE\"" \
  --skip-git-repo-check \
  -s danger-full-access \
  -C "$WORK" \
  "$(cat "$PROMPT_FILE")"
