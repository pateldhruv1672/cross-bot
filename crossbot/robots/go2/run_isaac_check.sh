#!/usr/bin/env bash
# Run crossbot/robots/go2/isaac_check.py with Isaac Sim 6.0.1 + Isaac Lab 3.0.0-beta2.patch1 on the DGX Spark.
# Extra Python packages (torch 2.10 cu130 and Isaac Lab's runtime deps) live in ~/Dhruv/pydeps so the shared
# Isaac Sim install is not modified. Usage: crossbot/robots/go2/run_isaac_check.sh [--headless] [--out DIR] ...
set -e
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
LAB="${ISAACLAB_PATH:-$HOME/Dhruv/IsaacLab-3.0.0-beta2.patch1}"
SIM="${ISAAC_SIM_PATH:-$HOME/Dhruv/IsaacSim/_build/linux-aarch64/release}"
export DISPLAY=${DISPLAY:-:1} XAUTHORITY=${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority} PYTHONUNBUFFERED=1
unset CONDA_PREFIX CONDA_DEFAULT_ENV
SRC=""
for p in isaaclab isaaclab_assets isaaclab_tasks isaaclab_physx isaaclab_newton isaaclab_contrib isaaclab_ov isaaclab_ovphysx isaaclab_rl isaaclab_experimental isaaclab_tasks_experimental isaaclab_visualizers isaaclab_ppisp; do
  [ -d "$LAB/source/$p" ] && SRC="$SRC:$LAB/source/$p"
done
export PYTHONPATH="${SRC#:}:$HOME/Dhruv/pydeps/isaaclab3:$HOME/Dhruv/pydeps/isaacsim_torch:$REPO"
# Isaac Lab 3.0 forces headless unless a visualizer is requested, so ask for the Kit window by default.
case " $* " in *" --headless "*|*" --viz "*|*" --visualizer "*) EXTRA=() ;; *) EXTRA=(--viz kit) ;; esac
exec "$SIM/python.sh" "$REPO/crossbot/robots/go2/${GO2_SCRIPT:-isaac_check.py}" "${EXTRA[@]}" "$@"
