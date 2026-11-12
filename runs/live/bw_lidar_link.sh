#!/bin/bash
# Bandwidth-only lidar link test (go2nav): no Nav2 controllers, no robot command. $1 run id, $2 lidar mode (cloud15|cloud10|scan10), $3 domain
RUNID=$1; MODE=$2; DOM=${3:-46}; NAVWT=$HOME/Dhruv/wt/nav2-rolling-global; WT=$HOME/Dhruv/wt/pilot-exploration; OUT=$WT/runs/live/$RUNID; mkdir -p $OUT
source $WT/bridge/spark/ros_env.sh; export ROS_DOMAIN_ID=$DOM PYTHONPATH=$NAVWT:$PYTHONPATH
N=$(timeout 20 ros2 node list --no-daemon 2>/dev/null | grep -v '^$' | wc -l)
if [ "$N" != "0" ]; then echo "preflight FAILED: $N nodes already on domain $DOM" > $OUT/preflight.txt; timeout 20 ros2 node list --no-daemon >> $OUT/preflight.txt 2>&1; exit 3; fi
echo "preflight ok: domain $DOM empty" > $OUT/preflight.txt
SRC=cloud; [ "$MODE" = "scan10" ] && SRC=external
cd $NAVWT; git log --oneline -1 > $OUT/nav2_commit.txt
setsid ros2 launch launch/nav_go2.launch.py use_sim_time:=true slam_mode:=none nav:=false scan_source:=$SRC \
  cloud_topic:=/utlidar/cloud imu_topic:=/utlidar/imu odom_topic:=/odom lidar_frame:=utlidar_lidar > $OUT/nav2.log 2>&1 &
NAVPID=$!
/usr/bin/python3 -m crossbot.nav_stack.scan_link_probe --no-cloud --out $OUT/scan_link.json --duration ${PROBE_S:-420} > $OUT/probe.log 2>&1
kill -INT -- -$NAVPID 2>/dev/null; sleep 8; kill -TERM -- -$NAVPID 2>/dev/null; sleep 2
echo "lidar_mode=$MODE scan_source=$SRC domain=$DOM" > $OUT/mode.txt; echo done > $OUT/bw_done
