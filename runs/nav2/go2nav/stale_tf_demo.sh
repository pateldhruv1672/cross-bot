#!/bin/bash
# Mechanism demo for live7's 419.5 s map->odom (isolated domain 72, localhost, test world, no Isaac).
cd ~/Dhruv/wt/nav2-rolling-global; source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=72 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST PYTHONPATH=$PWD:${PYTHONPATH:-}
OUT=runs/nav2/go2nav/stale_tf_demo; mkdir -p $OUT
setsid ros2 launch launch/nav_go2.launch.py sim:=true nav:=false > $OUT/launch.log 2>&1 &
L=$!; sleep 30
W=$(pgrep -g $L -f 'nav_stack.world_node' | head -1); echo "world_pid=$W" > $OUT/steps.txt
kill -INT $W; sleep 4; echo "world stopped (simulation clock stops; slam_toolbox keeps running)" >> $OUT/steps.txt
cat > /tmp/go2nav_tfrec.py <<'EOF'
import rclpy, json, sys, time
from tf2_msgs.msg import TFMessage
from rosgraph_msgs.msg import Clock
rclpy.init(); n=rclpy.create_node('tfrec'); R={'map_odom':[], 'clock':[]}
n.create_subscription(TFMessage,'/tf',lambda m:[R['map_odom'].append(round(t.header.stamp.sec+t.header.stamp.nanosec*1e-9,3)) for t in m.transforms if t.header.frame_id=='map' and t.child_frame_id=='odom'],100)
n.create_subscription(Clock,'/clock',lambda m:R['clock'].append(round(m.clock.sec+m.clock.nanosec*1e-9,3)),100)
t0=time.time()
while time.time()-t0<float(sys.argv[2]): rclpy.spin_once(n,timeout_sec=0.05)
pubs=[i.node_name for i in n.get_publishers_info_by_topic('/tf')]
json.dump({'map_odom_n':len(R['map_odom']),'map_odom_unique':sorted(set(R['map_odom']))[-5:],'clock_n':len(R['clock']),'clock_range':[min(R['clock']),max(R['clock'])] if R['clock'] else None,'tf_publishers':pubs},open(sys.argv[1],'w'))
EOF
/usr/bin/python3 /tmp/go2nav_tfrec.py $OUT/after_stop.json 3
/usr/bin/python3 -m crossbot.nav_stack.world_node --ros-args -r __node:=nav_test_world2 -p robot:=go2 -p use_sim_time:=false -p cloud_topic:=/demo/unused_cloud > $OUT/world2.log 2>&1 &
W2=$!; sleep 3; echo "second simulation started (clock from 0, clouds to an unused topic)" >> $OUT/steps.txt
/usr/bin/python3 /tmp/go2nav_tfrec.py $OUT/after_restart.json 3
kill -INT $W2; sleep 1; kill -INT -- -$L; sleep 8; kill -TERM -- -$L 2>/dev/null; echo done >> $OUT/steps.txt
