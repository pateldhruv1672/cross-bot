#!/usr/bin/env bash
# Build the official Unitree ROS 2 message packages (unitree_api, unitree_go, unitree_hg) from unitree_ros2 into
# ~/Dhruv/ros2_unitree_ws without sudo. unitree_ros2 needs rosidl_generator_dds_idl, which Jazzy does not ship as a
# binary here, so it is built from ros2/rosidl_dds (jazzy) first.
set -euo pipefail
WS=${UNITREE_WS:-$HOME/Dhruv/ros2_unitree_ws}
COMMIT=${UNITREE_ROS2_COMMIT:-668d1ec5a05d1c38d3306bdca7d59f2ba3581a88}
mkdir -p "$WS/src"
tmp=$(mktemp -d)
git clone -q https://github.com/unitreerobotics/unitree_ros2.git "$tmp/unitree_ros2"
git -C "$tmp/unitree_ros2" checkout -q "$COMMIT"
rm -rf "$WS/src/unitree_api" "$WS/src/unitree_go" "$WS/src/unitree_hg"
cp -r "$tmp/unitree_ros2/cyclonedds_ws/src/unitree/"{unitree_api,unitree_go,unitree_hg} "$WS/src/"
[ -d "$WS/src/rosidl_dds" ] || git clone -q -b jazzy https://github.com/ros2/rosidl_dds.git "$WS/src/rosidl_dds"
echo "$COMMIT" > "$WS/UNITREE_ROS2_COMMIT"
cd "$WS"
env -i HOME="$HOME" PATH=/usr/bin:/bin bash -c "source /opt/ros/jazzy/setup.bash && \
  colcon build --packages-select rosidl_generator_dds_idl && source install/setup.bash && \
  colcon build --packages-select unitree_api unitree_go unitree_hg --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3 -DBUILD_TESTING=OFF"
rm -rf "$tmp"
echo "built: source /opt/ros/jazzy/setup.bash && source $WS/install/setup.bash"
