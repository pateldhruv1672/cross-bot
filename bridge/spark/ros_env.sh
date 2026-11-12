# Source this on the Spark to talk to the laptop simulator over Tailscale:  source bridge/spark/ros_env.sh
_R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=$(python3 -c "import json;print(json.load(open('$_R/bridge/config.json'))['ros']['domain_id'])")
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_STATIC_PEERS=$(python3 -c "import json;print(json.load(open('$_R/bridge/config.json'))['laptop']['tailscale_ip'])")
unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
