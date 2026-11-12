#!/bin/bash
# Stop every process of the navigation test (run_e2e, ros2 launch nav_*, nodes, missions). Safe to rerun.
# Excludes this script's own process group and its callers (their command lines may contain the same words).
self_pgids=" "
p=$$
while [ "$p" -gt 1 ]; do
  self_pgids="$self_pgids$(ps -o pgid= -p $p | tr -d ' ') "
  p=$(ps -o ppid= -p $p | tr -d ' ')
done
for i in 1 2 3; do
  PG=$(ps -eo pgid,args | grep -E 'crossbot.nav_stack.(run_e2e|mission|world_node)|launch/nav_(go2|g1).launch.py|configs/nav2/' \
       | grep -v grep | awk '{print $1}' | sort -u)
  todo=""
  for g in $PG; do case "$self_pgids" in *" $g "*) ;; *) todo="$todo $g";; esac; done
  [ -z "$todo" ] && break
  for g in $todo; do kill -INT -$g 2>/dev/null; done; sleep 10
  for g in $todo; do kill -KILL -$g 2>/dev/null; done; sleep 1
done
left=$(ps -eo pgid,pid,args | grep -E 'crossbot.nav_stack.(run_e2e|mission|world_node)|configs/nav2/' | grep -v grep | awk -v s="$self_pgids" 'index(s, " "$1" ")==0')
if [ -n "$left" ]; then echo "still running:"; echo "$left"; else echo "nav test: no processes left"; fi
