#!/usr/bin/env bash
# Claude Code harness: agent.sh {prompt_file} {work} {gpu}
# Backends:
#   - OpenRouter: ANTHROPIC_AUTH_TOKEN / OPENROUTER_API_KEY=sk-or-...
#   - Direct Anthropic: ANTHROPIC_API_KEY=sk-ant-...
set -euo pipefail
PROMPT_FILE="${1:?prompt_file}"
WORK="${2:?work}"
GPU="${3:-0}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
CLAUDE_BIN="${CLAUDE_BIN:-${HOME}/.local/bin/claude}"
ENV_FILE="${WHITEBOX_CLAUDE_ENV:-}"
WRAP="$ROOT/shared/blender_wrap"
SETTINGS="${CLAUDE_SETTINGS:-$HERE/settings.headless.json}"

if [[ ! -x "$CLAUDE_BIN" ]]; then
  CLAUDE_BIN="$(command -v claude || true)"
fi
if [[ -z "$CLAUDE_BIN" || ! -x "$CLAUDE_BIN" ]]; then
  echo "[claude/agent] claude CLI not found (set CLAUDE_BIN)" >&2
  exit 127
fi
if [[ ! -f "$PROMPT_FILE" ]]; then
  echo "[claude/agent] missing prompt: $PROMPT_FILE" >&2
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

# OpenRouter key may be pasted into ANTHROPIC_API_KEY; Claude Code wants it in AUTH_TOKEN.
if [[ -z "${ANTHROPIC_AUTH_TOKEN:-}" && -n "${ANTHROPIC_API_KEY:-}" && "${ANTHROPIC_API_KEY}" == sk-or-* ]]; then
  export ANTHROPIC_AUTH_TOKEN="${ANTHROPIC_API_KEY}"
  export ANTHROPIC_API_KEY=""
fi
if [[ -z "${ANTHROPIC_AUTH_TOKEN:-}" && -n "${OPENROUTER_API_KEY:-}" ]]; then
  export ANTHROPIC_AUTH_TOKEN="${OPENROUTER_API_KEY}"
  export ANTHROPIC_API_KEY=""
fi

if [[ -n "${ANTHROPIC_AUTH_TOKEN:-}" ]]; then
  export ANTHROPIC_BASE_URL="${ANTHROPIC_BASE_URL:-https://openrouter.ai/api}"
  export ANTHROPIC_API_KEY=""
  KEY_SHOW="${ANTHROPIC_AUTH_TOKEN}"
elif [[ -n "${ANTHROPIC_API_KEY:-}" ]]; then
  KEY_SHOW="${ANTHROPIC_API_KEY}"
else
  echo "[claude/agent] need ANTHROPIC_AUTH_TOKEN / OPENROUTER_API_KEY (OpenRouter), or ANTHROPIC_API_KEY" >&2
  exit 2
fi

MODEL="${CLAUDE_MODEL:-${ANTHROPIC_MODEL:-claude-opus-5-5}}"
if [[ -n "${ANTHROPIC_AUTH_TOKEN:-}" ]]; then
  case "$MODEL" in
    claude-sonnet-5-5|sonnet-5.5|sonnet5.5)
      MODEL="anthropic/claude-sonnet-5.5"
      ;;
    claude-opus-5-5|opus-5.5|opus5.5)
      MODEL="anthropic/claude-opus-5.5"
      ;;
  esac
fi

EFFORT="${CLAUDE_EFFORT:-${CLAUDE_CODE_EFFORT_LEVEL:-high}}"
export CLAUDE_MODEL="$MODEL"
export ANTHROPIC_MODEL="$MODEL"
export CLAUDE_CODE_EFFORT_LEVEL="$EFFORT"
export CUDA_VISIBLE_DEVICES="$GPU"
export WHITEBOX_GPU="$GPU"
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$WRAP:${HOME}/.local/bin:${PATH:-}"
export BLENDER="${BLENDER:-$WRAP/blender}"
export BLENDER_BIN="${BLENDER_BIN:-$BLENDER}"
export WHITEBOX_BLENDER_REAL="${WHITEBOX_BLENDER_REAL:-${BLENDER:-blender}}"
export WHITEBOX_CYCLES_GPU_PY="${WHITEBOX_CYCLES_GPU_PY:-$ROOT/agent/tools/cycles_gpu.py}"

# Root cannot use --dangerously-skip-permissions / bypassPermissions.
# Full Bash allowlist via settings.headless.json + acceptEdits for file tools.
PERM_ARGS=(--permission-mode acceptEdits)
if [[ "$(id -u)" -ne 0 ]]; then
  PERM_ARGS=(--dangerously-skip-permissions)
fi
SETTINGS_ARGS=()
if [[ -f "$SETTINGS" ]]; then
  SETTINGS_ARGS=(--settings "$SETTINGS")
fi

echo "[claude/agent] model=$MODEL effort=$EFFORT base=${ANTHROPIC_BASE_URL:-api.anthropic.com} work=$WORK gpu=$GPU env=${ENV_FILE:-none} key=${KEY_SHOW:0:12}... perm=${PERM_ARGS[*]} settings=${SETTINGS:-none}" >&2
cd "$WORK"
# Prompt via stdin so flag parsers cannot swallow it.
exec "$CLAUDE_BIN" -p \
  --model "$MODEL" \
  --effort "$EFFORT" \
  "${PERM_ARGS[@]}" \
  "${SETTINGS_ARGS[@]}" \
  < "$PROMPT_FILE"
