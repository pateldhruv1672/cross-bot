#!/usr/bin/env bash
# Cafe station cuRobo planner for the LOWERED xArm station (envs/coffee_lab/setup_station_lowered.json, top 0.784 m): its own
# systemd user unit and port; the shared planners (18733/18735/18736, 0.900 m setup) are never touched. Idempotent.
# NEVER probe the port with a raw TCP connect (single client; a connection closed before the handshake restarts it); use ss.
#   tools/curobo/start_cafe_planner.sh [PORT] [REPO]       stop: systemctl --user stop crossbot-cafe-planner-PORT
PORT=${1:-18737}; REPO=${2:-$HOME/Dhruv/wt/cafe-integration}; U=crossbot-cafe-planner-$PORT
SETUP=$REPO/envs/coffee_lab/setup_station_lowered.json
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
case "$PORT" in 18733|18735|18736) echo "refusing shared planner port $PORT"; exit 2;; esac
[ -f "$SETUP" ] || { echo "missing $SETUP"; exit 3; }
st=$(systemctl --user is-active "$U" 2>/dev/null)
if ss -ltn | grep -q "100.104.2.79:$PORT "; then
  if [ "$st" = "active" ] && systemctl --user show -p Environment "$U" | grep -q "setup_station_lowered.json"; then echo PLANNER_LISTENING; exit 0; fi
  echo "port $PORT is held by another process (not $U with the lowered setup)"; exit 4
fi
if [ "$st" != "active" ] && [ "$st" != "activating" ]; then
  systemctl --user reset-failed "$U" 2>/dev/null
  systemd-run --user --unit="$U" -p Restart=on-failure -p RestartSec=10 --setenv=CROSSBOT_SETUP="$SETUP" \
    --working-directory="$REPO" /bin/bash -c \
    "exec \$HOME/Dhruv/envs/curobo/bin/python \$HOME/Dhruv/cup-demo-data/planner_locked.py --port $PORT --host 100.104.2.79 >> \$HOME/Dhruv/review-logs/$U.log 2>&1" 2>&1 | head -2
fi
for i in $(seq 1 60); do
  if ss -ltn | grep -q "100.104.2.79:$PORT "; then echo PLANNER_READY; exit 0; fi
  sleep 2
done
echo PLANNER_NOT_READY; exit 1
