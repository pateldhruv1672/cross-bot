#!/usr/bin/env bash
# One-time setup on the DGX Spark for crossbot/robots/go2/run_isaac_check.sh:
#  - Isaac Lab 3.0.0-beta2.patch1 (the release that targets Isaac Sim 6.0.x; ~/Dhruv/IsaacLab main is 2.3.2 and
#    imports omni.physics.tensors.impl, which Isaac Sim 6.0.1 no longer ships)
#  - torch 2.10.0 cu130 and Isaac Lab's runtime deps, installed with --target into ~/Dhruv/pydeps so the shared
#    Isaac Sim Python is not modified. Safe to re-run: existing pieces are skipped.
set -e
SIM="${ISAAC_SIM_PATH:-$HOME/Dhruv/IsaacSim/_build/linux-aarch64/release}"
LAB="${ISAACLAB_PATH:-$HOME/Dhruv/IsaacLab-3.0.0-beta2.patch1}"
DEPS="$HOME/Dhruv/pydeps"
unset CONDA_PREFIX CONDA_DEFAULT_ENV
[ -d "$LAB" ] || git clone -q --depth 1 --branch v3.0.0-beta2.patch1 https://github.com/isaac-sim/IsaacLab.git "$LAB"
mkdir -p "$DEPS"
if [ ! -d "$DEPS/isaacsim_torch/torch" ]; then
  "$SIM/python.sh" -m pip install -q --target "$DEPS/isaacsim_torch" torch==2.10.0 \
    --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple
  # setuptools in a PYTHONPATH dir would shadow Kit's own; torch does not need it at runtime
  rm -rf "$DEPS/isaacsim_torch/setuptools" "$DEPS"/isaacsim_torch/setuptools-* "$DEPS/isaacsim_torch/_distutils_hack" \
         "$DEPS/isaacsim_torch/distutils-precedence.pth" "$DEPS/isaacsim_torch/pkg_resources"
fi
if [ ! -d "$DEPS/isaaclab3/hydra" ]; then
  "$SIM/python.sh" -m pip install -q --no-deps --target "$DEPS/isaaclab3" lazy_loader prettytable==3.3.0 wcwidth \
    gymnasium==1.2.1 cloudpickle farama-notifications 'flatdict>=4.1.0' warp-lang==1.13.0 einops hidapi==0.14.0.post2 \
    onnx ml_dtypes hydra-core omegaconf antlr4-python3-runtime==4.9.3
fi
echo "Isaac Lab: $LAB"; echo "extra packages: $DEPS/isaacsim_torch $DEPS/isaaclab3"
