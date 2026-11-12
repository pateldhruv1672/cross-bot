#!/usr/bin/env bash
set -e; cd "$(dirname "$0")"
export DISPLAY=${DISPLAY:-:1} XAUTHORITY=${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority}
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=43 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="$PWD/fastdds.xml" FASTDDS_DEFAULT_PROFILES_FILE="$PWD/fastdds.xml"
exec rviz2 -d "$PWD/cameras.rviz" --ros-args -p use_sim_time:=true
