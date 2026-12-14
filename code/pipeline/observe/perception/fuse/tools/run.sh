#!/bin/bash
ROOT=$(cd "$(dirname "$0")" && pwd)
source "$ROOT/../../../../env.sh"
exec "$WB_PYTHON" "$ROOT/solve.py" "$@"
