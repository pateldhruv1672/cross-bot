#!/usr/bin/env bash
# Pinned real m-explore-ros2, with metric world-frame OccupancyGrid corrections.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
WS=${CROSSBOT_EXPLORE_WS:-$HOME/Dhruv/ros_ws}
SRC="$WS/src/m-explore-ros2"
if [ ! -d "$SRC/.git" ]; then
  mkdir -p "$WS/src"
  git clone https://github.com/robo-friends/m-explore-ros2.git "$SRC"
  git -C "$SRC" checkout 326cf8a
fi
# Never reset a populated external checkout.
test "$(git -C "$SRC" rev-parse --short=7 HEAD)" = 326cf8a
PATCH="$ROOT/crossbot/nav_stack/m_explore_world.patch"
if git -C "$SRC" apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "Cross-Bot world-grid patch already applied"
else
  git -C "$SRC" diff --quiet || { echo "External checkout dirty; refusing to patch" >&2; exit 1; }
  git -C "$SRC" apply --check "$PATCH"
  git -C "$SRC" apply "$PATCH"
fi
set +u
source /opt/ros/jazzy/setup.bash
set -u
export PATH=/usr/bin:/bin:$PATH
cd "$WS"
MAKEFLAGS=-j4 /usr/bin/colcon build --symlink-install --parallel-workers 2 --packages-select explore_lite_msgs explore_lite multirobot_map_merge --cmake-force-configure --cmake-args -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=/usr/bin/python3 -DBUILD_TESTING=OFF
