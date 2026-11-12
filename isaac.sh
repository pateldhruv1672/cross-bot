#!/usr/bin/env bash
# Launch an Isaac Sim script from this folder with a visible window on the Spark desktop.
set -e; cd "$(dirname "$0")"
export DISPLAY=${DISPLAY:-:1} XAUTHORITY=${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority} PYTHONUNBUFFERED=1
unset CONDA_PREFIX CONDA_DEFAULT_ENV
[[ -f libalignment.so && libalignment.so -nt alignment.cpp ]] || g++ -O3 -ffp-contract=off -shared -fPIC alignment.cpp -o libalignment.so
exec "${ISAAC_SIM_PATH:-$HOME/Dhruv/IsaacSim/_build/linux-aarch64/release}/python.sh" "$@"
