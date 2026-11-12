#!/bin/bash
# Navigation end-to-end test on the Spark (no Isaac). --rviz shows the runs on the Spark desktop (:1).
source /opt/ros/jazzy/setup.bash
cd "$(dirname "$0")/../.."   # repo root of this checkout (works in worktrees)
export PYTHONPATH=$PWD:$PYTHONPATH
export DISPLAY=${DISPLAY:-:1} XAUTHORITY=${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority}
exec /usr/bin/python3 -m crossbot.nav_stack.run_e2e "$@"
