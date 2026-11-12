"""Shared world-frame mapping contracts, without an exploration scheduler.

Private SLAM frames are <robot>/map -> <robot>/odom -> <robot>/base_footprint.
Known world<-private_map poses are calibration priors, never occupancy truth.
"""
import math
from copy import deepcopy
from . import params
from .profiles import profile

UPSTREAM_REV = "326cf8a"

def start_pose(text):
    vals = [float(x) for x in text.split(",")]
    if len(vals) != 3 or not all(math.isfinite(x) for x in vals):
        raise ValueError("start pose must be finite world<-local_map x,y,yaw")
    return vals

def merge_params(poses, use_sim_time=True):
    if set(poses) != {"go2", "g1"}:
        raise ValueError("explicit Go2 AND G1 world<-local_map start poses required")
    p = dict(known_init_poses=True, merging_rate=2.0, discovery_rate=1.0,
             robot_map_topic="map", robot_map_updates_topic="map_updates",
             robot_namespace="", merged_map_topic="/map", world_frame="world",
             use_sim_time=use_sim_time)
    for robot, pose in poses.items():
        x, y, yaw = start_pose(pose) if isinstance(pose, str) else start_pose(",".join(map(str,pose)))
        for key,v in zip(("x","y","z","yaw"),(x,y,0.0,yaw)):
            p[f"/{robot}/map_merge/init_pose_{key}"] = v
    return p

def slam_params(robot, use_sim_time=True):
    p = deepcopy(params.slam(profile(robot), "mapping")["slam_toolbox"]["ros__parameters"])
    p.update(map_frame=f"{robot}/map", odom_frame=f"{robot}/odom",
             base_frame=f"{robot}/base_footprint", scan_topic=f"/{robot}/scan",
             use_sim_time=use_sim_time, use_lifecycle_manager=False)
    return p

def navigation_params(robot, use_sim_time=True):
    source = deepcopy(params.nav2(profile(robot)))
    substitutions = {"map":"world", "odom":f"{robot}/odom", "base_footprint":f"{robot}/base_footprint",
                     "/scan":f"/{robot}/scan", "/odometry/filtered":f"/{robot}/odometry/filtered"}
    def convert(value):
        if isinstance(value, dict): return {k:convert(v) for k,v in value.items()}
        if isinstance(value, list): return [convert(v) for v in value]
        return substitutions.get(value,value) if isinstance(value,str) else value
    out = convert(source)
    for name, item in out.items():
        p = item.get("ros__parameters")
        if p is None and name in ("global_costmap","local_costmap"):
            p = item[name]["ros__parameters"]
        if p is not None: p["use_sim_time"] = use_sim_time
    out["global_costmap"]["global_costmap"]["ros__parameters"]["static_layer"]["map_topic"] = "/map"
    return out
