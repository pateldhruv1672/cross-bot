"""Navigation for the Unitree GO2: EKF + pointcloud_to_laserscan + slam_toolbox + Nav2 waypoint following.

    source /opt/ros/jazzy/setup.bash
    ros2 launch launch/nav_go2.launch.py sim:=true                       # test world, mapping
    ros2 launch launch/nav_go2.launch.py use_sim_time:=false odom_topic:=/utlidar/robot_odom   # real robot
See docs/NAVIGATION.md for all arguments.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crossbot.nav_stack.launch_desc import generate  # noqa: E402


def generate_launch_description():
    return generate("go2")
