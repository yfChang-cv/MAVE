#!/bin/bash
# Blender for the white-model agent tools, with the pipeline's GPU and library setup.
#   bl.sh --background file.blend --python script.py -- args...
#
# Injects cycles_gpu.py so Cycles prefers OptiX and stays on CUDA_VISIBLE_DEVICES /
# WHITEBOX_GPU (avoids enabling every NVML GPU across parallel jobs).
set -euo pipefail
TOOLS="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "$TOOLS/../../env.sh"
# The CUDA compat libcuda fails cuInit with this driver; the system one goes first.
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

CYCLES_GPU_PY="${TOOLS}/cycles_gpu.py"
args=("$@")
new_args=()
injected=0
i=0
while [[ $i -lt ${#args[@]} ]]; do
  a="${args[$i]}"
  if [[ $injected -eq 0 && ( "$a" == "-P" || "$a" == "--python" || "$a" == "--python-expr" || "$a" == "--python-text" ) ]]; then
    new_args+=(-P "$CYCLES_GPU_PY")
    injected=1
  fi
  new_args+=("$a")
  i=$((i + 1))
done
if [[ $injected -eq 0 ]]; then
  new_args+=(-P "$CYCLES_GPU_PY")
fi

exec "$BLENDER" "${new_args[@]}"
