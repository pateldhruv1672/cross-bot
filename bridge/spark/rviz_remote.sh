#!/usr/bin/env bash
# RViz on the Spark desktop showing the laptop simulator's previews and TF over Tailscale.
cd "$(dirname "$0")"; source ./ros_env.sh
export DISPLAY=${DISPLAY:-:1} XAUTHORITY=${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority}
exec rviz2 -d "$PWD/remote.rviz" --ros-args -p use_sim_time:=true
