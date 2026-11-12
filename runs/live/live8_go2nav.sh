#!/bin/bash
# live7/live8 (go2nav); live8 adds: $2 ROS domain (preflight: must be empty), $3 lidar mode, SIM-ONLY nav2 overlay: Nav2 #43 with scan_guard + scan-link probe + waypoint mission, Spark side. $1 = run id.
# Laptop: coffee_pilot.py --ros go2 --go2-yaw-deg 0 --go2-sim-shaper configs/pilot/go2_sim_shaper.json (SIM-ONLY).
RUNID=$1; DOM=${2:-46}; MODE=${3:-scan10}; WT=$HOME/Dhruv/wt/pilot-exploration; NAVWT=$HOME/Dhruv/wt/nav2-rolling-global; OUT=$WT/runs/live/$RUNID; mkdir -p $OUT
source $WT/bridge/spark/ros_env.sh; export ROS_DOMAIN_ID=$DOM
N=$(timeout 20 ros2 node list --no-daemon 2>/dev/null | grep -v '^$' | wc -l)
if [ "$N" != "0" ]; then echo "preflight FAILED: $N nodes already on domain $DOM (stale publishers, e.g. an orphan slam_toolbox)" > $OUT/preflight.txt; exit 3; fi
echo "preflight ok: domain $DOM empty" > $OUT/preflight.txt
SRC=cloud; NOCLOUD=--no-cloud; [ "$MODE" = "scan10" ] && SRC=external
export PYTHONPATH=$NAVWT:$PYTHONPATH
cd $NAVWT; git log --oneline -1 > $OUT/nav2_commit.txt; (cd $WT; git log --oneline -1) > $OUT/pilot_commit.txt
setsid systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 ros2 launch launch/nav_go2.launch.py use_sim_time:=true slam_mode:=mapping \
  cloud_topic:=/utlidar/cloud imu_topic:=/utlidar/imu odom_topic:=/odom lidar_frame:=utlidar_lidar scan_source:=$SRC nav2_overlay:=configs/nav2/go2/nav2_sim_surrogate.yaml guard_event_log:=$OUT/scan_guard_events.jsonl > $OUT/nav2.log 2>&1 &
NAVPID=$!; echo $NAVPID > $OUT/nav2.pid
/usr/bin/python3 -m crossbot.nav_stack.scan_link_probe $NOCLOUD --out $OUT/scan_link.json --duration 2700 > $OUT/probe.log 2>&1 &
PROBEPID=$!; echo $PROBEPID > $OUT/probe.pid
(timeout 2700 ros2 topic echo /cmd_vel geometry_msgs/msg/Twist --csv > $OUT/cmd_vel.csv 2>/dev/null &)
(timeout 2700 ros2 topic echo /ground_truth/collisions std_msgs/msg/Int32 --csv > $OUT/collisions.csv 2>/dev/null &)
META=""
for i in $(seq 1 300); do M=$(timeout 8 ros2 topic echo /pilot/meta --once --qos-durability transient_local --qos-reliability reliable --field data 2>/dev/null | grep created_wall | head -1); if [ -n "$M" ]; then META="$M"; break; fi; sleep 3; done
echo "$META" > $OUT/pilot_meta.txt; echo "meta_wall=$(date +%s)" >> $OUT/timeline.txt
sleep 45
timeout 20 ros2 run tf2_ros tf2_echo world map --ros-args -p use_sim_time:=true > $OUT/world_to_map.txt 2>&1
echo "mission_start_wall=$(date +%s)" >> $OUT/timeline.txt
timeout 1500 /usr/bin/python3 -m crossbot.nav_stack.mission --robot go2 --phase mapping --map-origin 0.5,1.7,0.0 \
  --waypoints "1.6,1.7,0.0;1.6,0.9,-1.5708" --score-map none --timeout 1300 --ready-timeout 400 --out $OUT/mission.json > $OUT/mission.log 2>&1
echo "mission_exit=$? wall=$(date +%s)" >> $OUT/timeline.txt
sleep 5
kill -INT $PROBEPID; sleep 8
kill -INT -- -$NAVPID 2>/dev/null; sleep 10; kill -TERM -- -$NAVPID 2>/dev/null; sleep 3
pkill -TERM -f "params-file $NAVWT/configs/nav2/go2" -U $(id -u) 2>/dev/null   # only this worktree's Nav2 configs
echo done > $OUT/live_done
