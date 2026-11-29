"""Launch description shared by launch/nav_go2.launch.py and launch/nav_g1.launch.py (ROS 2 Jazzy).

Starts: static TFs (base_footprint -> base -> lidar/imu, from configs/nav2/robots.yaml), robot_localization EKF,
pointcloud_to_laserscan, slam_toolbox (mapping or localization), the Nav2 servers incl. waypoint_follower, and
optionally the test world (sim:=true). Every topic and the lidar frame can be overridden, so the same launch serves the
test world, Isaac Sim and the real robots.
"""
from __future__ import annotations
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable, TimerAction
from launch.events import matches_action
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode, Node
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from lifecycle_msgs.msg import Transition

from .profiles import REPO, profile

from .params import NAV2_NODES, scan_guard as scan_guard_params  # noqa: E402  (single definition, importable without ROS)


def scan_guard_process(sim_time: bool, prefix: str = "", namespace: str = "", event_log: str = ""):
    """crossbot.nav_stack.scan_guard: stop (collision_monitor heartbeat) + cancel goals while /scan or SLAM input is stale."""
    from launch.actions import ExecuteProcess
    prm = dict(scan_guard_params(prefix), use_sim_time=sim_time, event_log=event_log)
    cmd = ["/usr/bin/python3", "-m", "crossbot.nav_stack.scan_guard", "--ros-args", "-r", "__node:=scan_guard"]
    if namespace:
        cmd += ["-r", f"__ns:=/{namespace}"]
    for k, v in prm.items():
        if v == "":
            continue                      # rcl rejects an empty override ("-p event_log:=")
        cmd += ["-p", f"{k}:={str(v).lower() if isinstance(v, bool) else v}"]
    pp = str(REPO) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    return ExecuteProcess(cmd=cmd, name=f"scan_guard{'_' + namespace if namespace else ''}", output="log",
                          additional_env={"PYTHONPATH": pp})


def _bool(s: str) -> bool:
    return str(s).lower() in ("1", "true", "yes", "on")


def _static_tf(name, xyz, rpy, parent, child, use_sim_time):
    args = ["--x", str(xyz[0]), "--y", str(xyz[1]), "--z", str(xyz[2]), "--roll", str(rpy[0]), "--pitch", str(rpy[1]),
            "--yaw", str(rpy[2]), "--frame-id", parent, "--child-frame-id", child]
    return Node(package="tf2_ros", executable="static_transform_publisher", name=name, arguments=args,
                parameters=[{"use_sim_time": use_sim_time}], output="log")


def _setup(context, robot: str):
    g = lambda k: LaunchConfiguration(k).perform(context)
    p = profile(robot)
    cfg = REPO / "configs" / "nav2" / robot
    sim_time = _bool(g("use_sim_time"))
    lidar_frame = g("lidar_frame") or p["lidar"]["frame"]
    topics = {k: (g(f"{k}_topic") or v) for k, v in p["topics"].items()}
    base = p["base_frame"]
    acts = []
    if _bool(g("publish_base_tf")):
        acts.append(_static_tf("tf_footprint_base", [0, 0, p["base_height"]], [0, 0, 0], "base_footprint", base, sim_time))
    if _bool(g("publish_sensor_tf")):
        acts.append(_static_tf("tf_base_lidar", p["lidar"]["xyz"], p["lidar"]["rpy"], p["lidar"]["parent"], lidar_frame, sim_time))
        acts.append(_static_tf("tf_base_imu", p["imu"]["xyz"], p["imu"]["rpy"], p["imu"]["parent"], p["imu"]["frame"], sim_time))
    if _bool(g("sim")):
        acts.append(_world_process(robot, g, topics, lidar_frame))
    acts.append(Node(package="robot_localization", executable="ekf_node", name="ekf_filter_node", output="log",
                     parameters=[str(cfg / "ekf.yaml"), {"use_sim_time": sim_time}],
                     remappings=[("odom", topics["odom"]), ("imu", topics["imu"])]))
    if g("scan_source") == "cloud":
        acts.append(Node(package="pointcloud_to_laserscan", executable="pointcloud_to_laserscan_node", name="pointcloud_to_laserscan",
                         output="log", parameters=[str(cfg / "scan.yaml"), {"use_sim_time": sim_time}],
                         remappings=[("cloud_in", topics["cloud"]), ("scan", "/scan")]))
    elif g("scan_source") != "external":
        raise RuntimeError("scan_source must be cloud | external")
    mode = g("slam_mode")
    if mode not in ("mapping", "localization", "none"):
        raise RuntimeError(f"slam_mode must be mapping, localization or none, got {mode!r}")
    if mode != "none":
        sp = {"use_sim_time": sim_time, "use_lifecycle_manager": False}
        if mode == "localization":
            if not g("map"):
                raise RuntimeError("slam_mode:=localization needs map:=<posegraph path without extension>")
            sp["map_file_name"] = g("map")
            sp["map_start_pose"] = [float(v) for v in g("map_start_pose").split(",")]
        # slam_toolbox's own launch pattern: configure on start, activate once inactive (no bond, which once lost the
        # configure response under load and left slam_toolbox unconfigured)
        slam = LifecycleNode(package="slam_toolbox",
                             executable="async_slam_toolbox_node" if mode == "mapping" else "localization_slam_toolbox_node",
                             name="slam_toolbox", namespace="", output="log", parameters=[str(cfg / f"slam_{mode}.yaml"), sp])
        acts.append(slam)
        acts.append(EmitEvent(event=ChangeState(lifecycle_node_matcher=matches_action(slam),
                                                transition_id=Transition.TRANSITION_CONFIGURE)))
        acts.append(RegisterEventHandler(OnStateTransition(
            target_lifecycle_node=slam, start_state="configuring", goal_state="inactive",
            entities=[EmitEvent(event=ChangeState(lifecycle_node_matcher=matches_action(slam),
                                                  transition_id=Transition.TRANSITION_ACTIVATE))])))
    if _bool(g("nav")):
        nav = str(cfg / "nav2.yaml")
        common = {"use_sim_time": sim_time}
        if g("nav2_overlay"):                       # e.g. configs/nav2/go2/nav2_sim_surrogate.yaml (SIM-ONLY), applied after nav2.yaml
            nav = [nav, str((REPO / g("nav2_overlay")) if not os.path.isabs(g("nav2_overlay")) else g("nav2_overlay"))]
        else:
            nav = [nav]
        to_nav = [("cmd_vel", "cmd_vel_nav")]
        acts += [
            Node(package="nav2_controller", executable="controller_server", output="log", parameters=[*nav, common], remappings=to_nav),
            Node(package="nav2_smoother", executable="smoother_server", name="smoother_server", output="log", parameters=[*nav, common]),
            Node(package="nav2_planner", executable="planner_server", name="planner_server", output="log", parameters=[*nav, common]),
            Node(package="nav2_behaviors", executable="behavior_server", name="behavior_server", output="log", parameters=[*nav, common],
                 remappings=to_nav),
            Node(package="nav2_bt_navigator", executable="bt_navigator", name="bt_navigator", output="log", parameters=[*nav, common]),
            Node(package="nav2_waypoint_follower", executable="waypoint_follower", name="waypoint_follower", output="log",
                 parameters=[*nav, common]),
            Node(package="nav2_velocity_smoother", executable="velocity_smoother", name="velocity_smoother", output="log",
                 parameters=[*nav, common], remappings=[("cmd_vel", "cmd_vel_nav")]),
            # last stage before the robot: zero velocity while /scan is stale (params.SCAN_STALE_STOP_S)
            Node(package="nav2_collision_monitor", executable="collision_monitor", name="collision_monitor", output="log",
                 parameters=[*nav, common], remappings=[("cmd_vel", topics["cmd_vel"])]),
            # heartbeat source of collision_monitor + goal cancellation while /scan or slam_toolbox's input is stale
            scan_guard_process(sim_time, event_log=g("guard_event_log")),
            # started after the servers have been discovered: under DDS load (20k-point clouds, RViz) an early
            # change_state call to a just-started server once lost its response and aborted the whole bring-up
            TimerAction(period=float(g("lifecycle_delay")), actions=[
                Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_navigation",
                     output="log", parameters=[{"use_sim_time": sim_time, "autostart": True, "node_names": NAV2_NODES,
                                                "bond_timeout": 4.0}])]),
        ]
    if _bool(g("rviz")):
        acts.append(Node(package="rviz2", executable="rviz2", name="rviz2", output="log",
                         arguments=["-d", str(REPO / "configs" / "nav2" / "nav.rviz")], parameters=[{"use_sim_time": sim_time}]))
    return acts


def _world_process(robot, g, topics, lidar_frame):
    from launch.actions import ExecuteProcess
    cmd = ["/usr/bin/python3", "-m", "crossbot.nav_stack.world_node", "--ros-args", "-r", "__node:=nav_test_world",
           "-p", f"robot:={robot}", "-p", f"seed:={g('seed')}",
           "-p", f"start_x:={g('start_x')}", "-p", f"start_y:={g('start_y')}", "-p", f"start_yaw:={g('start_yaw')}",
           "-p", f"real_time_factor:={g('real_time_factor')}",
           "-p", f"cloud_dropout:={g('cloud_dropout') or 'none'}",
           "-p", f"cloud_topic:={topics['cloud']}", "-p", f"imu_topic:={topics['imu']}",
           "-p", f"odom_topic:={topics['odom']}", "-p", f"cmd_vel_topic:={topics['cmd_vel']}", "-p", f"lidar_frame:={lidar_frame}"]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return ExecuteProcess(cmd=cmd, name="nav_test_world", output="screen", additional_env={"PYTHONPATH": env["PYTHONPATH"]})


def generate(robot: str) -> LaunchDescription:
    p = profile(robot)
    args = [
        ("use_sim_time", "true", "Use /clock (test world, Isaac Sim). false on the real robot."),
        ("sim", "false", "Start the deterministic test world (crossbot/nav_stack/world_node.py)."),
        ("publish_base_tf", "true", "Publish base_footprint -> base at the nominal standing height."),
        ("publish_sensor_tf", "true", "Publish base -> lidar/imu from the URDF mount. false when robot_state_publisher runs the URDF."),
        ("slam_mode", "mapping", "mapping | localization | none"),
        ("map", "", "slam_toolbox pose graph (path without extension) for localization."),
        ("map_start_pose", "0.0,0.0,0.0", "Initial pose x,y,yaw in the map frame for localization."),
        ("nav", "true", "Start the Nav2 servers and waypoint follower."),
        ("rviz", "false", "Start RViz with configs/nav2/nav.rviz."),
        ("cloud_topic", "", f"PointCloud2 input (default {p['topics']['cloud']})."),
        ("imu_topic", "", f"sensor_msgs/Imu input (default {p['topics']['imu']})."),
        ("odom_topic", "", f"Leg odometry nav_msgs/Odometry (default {p['topics']['odom']})."),
        ("cmd_vel_topic", "", f"Velocity command output (default {p['topics']['cmd_vel']})."),
        ("lidar_frame", "", f"Lidar frame id (default {p['lidar']['frame']})."),
        ("seed", "0", "Test world noise seed."),
        ("start_x", "1.0", "Test world start x [m] in the lab frame."),
        ("start_y", "1.0", "Test world start y [m]."),
        ("start_yaw", "0.0", "Test world start yaw [rad]."),
        ("real_time_factor", "1.0", "Test world speed relative to wall time."),
        ("cloud_dropout", "", "Test world only: 't0,duration' sim seconds without lidar clouds (fail-safe test)."),
        ("scan_source", "cloud", "cloud: run pointcloud_to_laserscan here on cloud_topic; external: /scan comes from the robot/simulator side."),
        ("nav2_overlay", "", "Extra Nav2 params file applied after nav2.yaml (SIM-ONLY surrogate overlay; empty = shared config only)."),
        ("guard_event_log", "", "scan_guard: append its stale/recovered/cancel events (JSON lines) to this file."),
        ("lifecycle_delay", "5.0", "Seconds before the Nav2 lifecycle manager starts bringing the servers up."),
    ]
    ld = [DeclareLaunchArgument(n, default_value=d, description=h) for n, d, h in args]
    ld.append(SetEnvironmentVariable("RCUTILS_COLORIZED_OUTPUT", "0"))
    ld.append(OpaqueFunction(function=_setup, kwargs={"robot": robot}))
    return LaunchDescription(ld)
