"""Two private slam_toolbox mappers + real m-explore map_merge -> /map (world).
Requires both robot TF/scan adapters. No prior map, no exploration executor here.
"""
import os
import tempfile
import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler, TimerAction
from launch.events import matches_action
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, LifecycleNode
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from lifecycle_msgs.msg import Transition
from .shared import merge_params, slam_params, navigation_params, start_pose
from .launch_desc import NAV2_NODES, _static_tf, scan_guard_process

def setup(context):
    g = lambda k: LaunchConfiguration(k).perform(context)
    sim = g("use_sim_time").lower() in ("true","1")
    poses = {r:start_pose(g(f"{r}_start")) for r in ("go2","g1")}
    acts = [Node(package="multirobot_map_merge", executable="map_merge", name="map_merge",
                  parameters=[merge_params(poses,sim)], output="log")]
    for r, (x,y,yaw) in poses.items():
        acts.append(_static_tf(f"world_{r}_map",[x,y,0.],[0.,0.,yaw],"world",r+"/map",sim))
        slam = LifecycleNode(package="slam_toolbox", executable="async_slam_toolbox_node", name="slam_toolbox",
                             namespace=r, parameters=[slam_params(r,sim)], output="log",
                             remappings=[("map",f"/{r}/map"),("map_updates",f"/{r}/map_updates"),
                                         ("/tf","/tf"),("/tf_static","/tf_static")])
        acts += [slam, EmitEvent(event=ChangeState(lifecycle_node_matcher=matches_action(slam),
                                                  transition_id=Transition.TRANSITION_CONFIGURE)),
                 RegisterEventHandler(OnStateTransition(target_lifecycle_node=slam,
                   start_state="configuring", goal_state="inactive", entities=[EmitEvent(event=ChangeState(
                   lifecycle_node_matcher=matches_action(slam), transition_id=Transition.TRANSITION_ACTIVATE))]))]
        if g("nav").lower() not in ("true","1"): continue
        # A real YAML namespace root is required for each costmap child node too.
        fd, path = tempfile.mkstemp(prefix=f"crossbot_shared_{r}_",suffix=".yaml")
        with os.fdopen(fd,"w") as f: yaml.safe_dump({r:navigation_params(r,sim)},f)
        packages={"controller_server":"nav2_controller","smoother_server":"nav2_smoother",
                  "planner_server":"nav2_planner","behavior_server":"nav2_behaviors",
                  "bt_navigator":"nav2_bt_navigator","waypoint_follower":"nav2_waypoint_follower",
                  "velocity_smoother":"nav2_velocity_smoother","collision_monitor":"nav2_collision_monitor"}
        for name,pkg in packages.items():
            remap=[]
            if name in ("controller_server","behavior_server"): remap=[("cmd_vel","cmd_vel_nav")]
            if name=="velocity_smoother": remap=[("cmd_vel","cmd_vel_nav")]  # -> <r>/cmd_vel_smoothed -> collision_monitor -> <r>/cmd_vel
            acts.append(Node(package=pkg,executable=name,name=name,namespace=r,
                              parameters=[path],remappings=remap,output="log"))
        acts.append(scan_guard_process(sim, prefix=r, namespace=r))   # /<r>/scan_guard/{heartbeat,state}
        acts.append(TimerAction(period=5.,actions=[Node(package="nav2_lifecycle_manager",executable="lifecycle_manager",
                     name="lifecycle_manager_navigation",namespace=r,parameters=[dict(use_sim_time=sim,autostart=True,
                     node_names=NAV2_NODES,bond_timeout=4.)],output="log")]))
    return acts

def generate():
    return LaunchDescription([
        DeclareLaunchArgument("go2_start",description="world<-go2/map x,y,yaw, calibrated start, required"),
        DeclareLaunchArgument("g1_start",description="world<-g1/map x,y,yaw, calibrated start, required"),
        DeclareLaunchArgument("use_sim_time",default_value="true"),
        DeclareLaunchArgument("nav",default_value="false",description="Enable both Nav2 stacks after TF/scan adapters are verified"),
        OpaqueFunction(function=setup)])
