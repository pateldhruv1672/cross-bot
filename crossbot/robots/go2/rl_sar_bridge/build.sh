#!/usr/bin/env bash
# Build the rl_sar policy bridge against the pinned rl_sar checkout and the fvdb env's libtorch (Spark, aarch64).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
RL_SAR_ROOT="${RL_SAR_ROOT:-$HOME/Dhruv/rl_sar}"
RL_SAR_COMMIT=376d42c9b128f963ab08579762d5a216a976ce39
TORCH_PY="${TORCH_PY:-$HOME/miniforge3/envs/fvdb/bin/python}"
if [ ! -d "$RL_SAR_ROOT/.git" ]; then git clone https://github.com/fan-ziqi/rl_sar.git "$RL_SAR_ROOT"; fi
git -C "$RL_SAR_ROOT" fetch -q origin && git -C "$RL_SAR_ROOT" checkout -q "$RL_SAR_COMMIT"
TORCH_CMAKE="$(env -u PYTHONPATH "$TORCH_PY" -c 'import torch,os;print(os.path.join(os.path.dirname(torch.__file__),"share","cmake"))')"
BUILD="${BUILD_DIR:-$HOME/Dhruv/build/rl_sar_bridge}"
cmake -S "$HERE" -B "$BUILD" -DRL_SAR_ROOT="$RL_SAR_ROOT" -DCMAKE_PREFIX_PATH="$TORCH_CMAKE" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD" -j 8
echo "$BUILD/rl_sar_bridge"
