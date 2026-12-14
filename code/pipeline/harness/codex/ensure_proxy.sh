#!/usr/bin/env bash
# Ensure local OpenRouter inject proxy is listening (pins + reasoning.effort=high).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST="${OPENROUTER_PROXY_HOST:-127.0.0.1}"
PORT="${OPENROUTER_PROXY_PORT:-8787}"
PINS="${OPENROUTER_PINS:-$HERE/provider_pins.json}"
UPSTREAM_PROXY="${OPENROUTER_UPSTREAM_PROXY:-${HTTPS_PROXY:-${HTTP_PROXY:-http://127.0.0.1:7897}}}"
PY="${WB_PYTHON:-python3}"
LOG="${OPENROUTER_PROXY_LOG:-/tmp/mave-or-proxy.log}"

if (echo >/dev/tcp/"$HOST"/"$PORT") >/dev/null 2>&1; then
  echo "[or-proxy] already up on ${HOST}:${PORT}" >&2
  exit 0
fi

nohup "$PY" "$HERE/proxy.py" \
  --host "$HOST" --port "$PORT" \
  --pins "$PINS" \
  --upstream-proxy "$UPSTREAM_PROXY" \
  >>"$LOG" 2>&1 &
echo $! > /tmp/mave-or-proxy.pid

for _ in $(seq 1 50); do
  if (echo >/dev/tcp/"$HOST"/"$PORT") >/dev/null 2>&1; then
    echo "[or-proxy] started pid=$(cat /tmp/mave-or-proxy.pid) ${HOST}:${PORT} pins=$PINS" >&2
    exit 0
  fi
  sleep 0.1
done
echo "[or-proxy] failed to start; see $LOG" >&2
exit 1
