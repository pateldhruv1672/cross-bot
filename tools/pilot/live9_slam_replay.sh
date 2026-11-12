#!/bin/bash
# isolated domain 73, localhost; real slam_toolbox with the live params; one replay per call ($1 = output json)
source /opt/ros/jazzy/setup.bash; export ROS_DOMAIN_ID=73 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
CFG=$HOME/Dhruv/wt/nav2-rolling-global/configs/nav2/go2/slam_mapping.yaml
setsid ros2 run slam_toolbox async_slam_toolbox_node --ros-args --params-file $CFG -p use_sim_time:=true > $1.slam.log 2>&1 &
S=$!
E=""; if [ "${3:-dr}" = "ekf" ]; then setsid ros2 run robot_localization ekf_node --ros-args --params-file $HOME/Dhruv/wt/nav2-rolling-global/configs/nav2/go2/ekf.yaml -p use_sim_time:=true > $1.ekf.log 2>&1 & E=$!; fi
sleep 4
for i in 1 2 3 4 5 6; do
  st=$(timeout 20 ros2 lifecycle get /slam_toolbox --no-daemon 2>/dev/null | awk '{print $1}')
  [ "$st" = "active" ] && break
  [ "$st" = "unconfigured" ] && timeout 30 ros2 lifecycle set /slam_toolbox configure --no-daemon >/dev/null 2>&1
  [ "$st" = "inactive" ] && timeout 30 ros2 lifecycle set /slam_toolbox activate --no-daemon >/dev/null 2>&1
  sleep 2
done
echo "slam_state=$st"; [ "$st" = "active" ] || { kill -INT -- -$S; exit 4; }
/usr/bin/python3 $HOME/Dhruv/wt/pilot-exploration/tools/pilot/live9_slam_replay.py $1 ${2:-0.35} ${3:-dr}
kill -INT -- -$S; [ -n "$E" ] && kill -INT -- -$E; sleep 3; kill -TERM -- -$S 2>/dev/null; [ -n "$E" ] && kill -TERM -- -$E 2>/dev/null; true
