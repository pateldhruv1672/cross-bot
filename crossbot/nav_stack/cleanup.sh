#!/bin/bash
# Stop every process of the navigation test (run_e2e, ros2 launch nav_*, nodes, missions). Safe to rerun.
# Only touches processes whose ROS_DOMAIN_ID is NAV_TEST_DOMAIN_ID (default 61, run_e2e.sh), so a live pilot on another
# domain (e.g. Isaac on 44) is never stopped. Excludes this script's own process group and its callers (their command lines may contain the same words).
DOM=${NAV_TEST_DOMAIN_ID:-61}
self_pgids=" "
p=$$
while [ "$p" -gt 1 ]; do
  self_pgids="$self_pgids$(ps -o pgid= -p $p | tr -d ' ') "
  p=$(ps -o ppid= -p $p | tr -d ' ')
done
for i in 1 2 3; do
  PG=""
  for pid in $(ps -eo pid,args | grep -E 'crossbot.nav_stack.(run_e2e|mission|world_node)|launch/nav_(go2|g1).launch.py|configs/nav2/' \
       | grep -v grep | awk '{print $1}'); do
    tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | grep -qx "ROS_DOMAIN_ID=$DOM" && PG="$PG $(ps -o pgid= -p $pid | tr -d ' ')"
  done
  PG=$(echo $PG | tr ' ' '\n' | sort -u)
  todo=""
  for g in $PG; do case "$self_pgids" in *" $g "*) ;; *) todo="$todo $g";; esac; done
  [ -z "$todo" ] && break
  for g in $todo; do kill -INT -$g 2>/dev/null; done; sleep 10
  for g in $todo; do kill -KILL -$g 2>/dev/null; done; sleep 1
done
left=""
for pid in $(ps -eo pid,args | grep -E 'crossbot.nav_stack.(run_e2e|mission|world_node)|configs/nav2/' | grep -v grep | awk '{print $1}'); do
  tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | grep -qx "ROS_DOMAIN_ID=$DOM" && left="$left $pid"
done
if [ -n "$left" ]; then echo "still running:"; echo "$left"; else echo "nav test (domain $DOM): no processes left"; fi
