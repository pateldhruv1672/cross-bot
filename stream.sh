#!/usr/bin/env bash
# Live ROS 2 stream of all three simulated D435i cameras (visible Isaac window). Same conventions as ~/Dhruv/d435i_sim/run.sh.
set -e; cd "$(dirname "$0")"
export DISPLAY=${DISPLAY:-:1} XAUTHORITY=${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority} PYTHONUNBUFFERED=1
export ROS_DOMAIN_ID=43 ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="$PWD/fastdds.xml" FASTDDS_DEFAULT_PROFILES_FILE="$PWD/fastdds.xml"
unset CONDA_PREFIX CONDA_DEFAULT_ENV
[[ -f libalignment.so && libalignment.so -nt alignment.cpp ]] || g++ -O3 -ffp-contract=off -shared -fPIC alignment.cpp -o libalignment.so
exec "${ISAAC_SIM_PATH:-$HOME/Dhruv/IsaacSim/_build/linux-aarch64/release}/python.sh" "$PWD/camera_stream.py" "$@"
