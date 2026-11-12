"""Navigation for the Unitree G1: EKF + pointcloud_to_laserscan + slam_toolbox + Nav2 waypoint following.

    source /opt/ros/jazzy/setup.bash
    ros2 launch launch/nav_g1.launch.py sim:=true                       # test world, mapping
    ros2 launch launch/nav_g1.launch.py use_sim_time:=false   # real robot
See docs/NAVIGATION.md for all arguments.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crossbot.nav_stack.launch_desc import generate  # noqa: E402


def generate_launch_description():
    return generate("g1")
