"""Waypoint mission runner for the navigation test (ROS 2 Jazzy, nav2_simple_commander).

    /usr/bin/python3 -m crossbot.nav_stack.mission --robot go2 --phase localization --map-origin 1,1,0 \
        --waypoints "11,3.4,0;8,5.2,3.14;4.5,1.2,3.14;1.5,4.5,1.57" --out runs/nav2/go2_loc.json

Waypoints are in the lab (world) frame and converted to the map frame with --map-origin (the world pose where mapping
started). Records ground truth from the test world (/ground_truth/odom) and reports success, path length, sim time,
per-waypoint closest approach, final position error, the SLAM pose error at the end and collisions. In the mapping
phase it also saves the slam_toolbox pose graph and the occupancy grid and scores the map against the true geometry.
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np

from .metrics import scan_stream_stats, mission_evidence, map_accuracy, map_to_world, occupied_points, path_length, waypoint_report, world_to_map
from .world import default_lab


def parse_poses(s: str):
    return [[float(v) for v in p.split(",")] for p in s.split(";") if p.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", required=True)
    ap.add_argument("--phase", choices=["mapping", "localization"], required=True)
    ap.add_argument("--map-origin", required=True, help="world pose x,y,yaw of the map frame (robot pose when mapping started)")
    ap.add_argument("--waypoints", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-map", default="", help="mapping phase: path prefix for the pose graph + map")
    ap.add_argument("--timeout", type=float, default=600.0, help="wall-clock limit [s]")
    ap.add_argument("--tolerance", type=float, default=0.25, help="waypoint reached if the robot came within this [m]")
    ap.add_argument("--min-map-cells", type=int, default=1,
                    help="readiness gate: occupied cells /map must have before goals are sent (a robot facing a wall legitimately "
                         "sees little until it moves, so keep this low; the global-costmap check below is the real gate)")
    ap.add_argument("--ready-timeout", type=float, default=60.0, help="wall-clock limit for the readiness gate [s]")
    ap.add_argument("--guard-resends", type=int, default=3,
                    help="after scan_guard cancels the mission (stale /scan or SLAM input), wait until it reports ok again and "
                         "resend the remaining waypoints, at most this many times (0 = the cancel ends the mission)")
    ap.add_argument("--guard-wait", type=float, default=120.0, help="wall-clock limit to wait for scan_guard 'ok' after a cancel [s]")
    ap.add_argument("--score-map", choices=["test_world", "none"], default="test_world",
                    help="score /map against the test world's geometry (meaningless in Isaac or on a robot: use none)")
    a = ap.parse_args(argv)

    import rclpy
    from rclpy.duration import Duration
    from rclpy.parameter import Parameter
    from rclpy.time import Time
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry, OccupancyGrid
    from sensor_msgs.msg import LaserScan
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import Int32, String
    from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
    import tf2_ros

    origin = [float(v) for v in a.map_origin.split(",")]
    wps_world = parse_poses(a.waypoints)
    rclpy.init()
    nav = BasicNavigator(node_name="nav_mission")
    nav.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])
    gt, cols, grid = [], [None], {}
    nav.create_subscription(Odometry, "/ground_truth/odom", lambda m: gt.append(
        (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, m.pose.pose.position.x, m.pose.pose.position.y,
         2 * math.atan2(m.pose.pose.orientation.z, m.pose.pose.orientation.w))), 100)
    scans = []
    nav.create_subscription(LaserScan, "/scan", lambda m: scans.append(
        (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, nav.get_clock().now().nanoseconds * 1e-9)), qos_profile_sensor_data)
    nav.create_subscription(Int32, "/ground_truth/collisions", lambda m: cols.__setitem__(0, m.data), 10)
    nav.create_subscription(OccupancyGrid, "/map", lambda m: grid.update(msg=m),
                            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
    nav.create_subscription(OccupancyGrid, "/global_costmap/costmap", lambda m: grid.update(costmap=m), 1)
    guard = {"last": None, "transitions": [], "cancels_seen": 0}

    def on_guard(m):
        d = json.loads(m.data)
        guard["last"] = d
        if d.get("transition"):
            guard["transitions"].append({k: d.get(k) for k in ("t", "transition", "scan_age_s", "slam_age_s", "reason")})
    nav.create_subscription(String, "/scan_guard/state", on_guard,
                            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
    tfb = tf2_ros.Buffer(cache_time=Duration(seconds=30))
    tf2_ros.TransformListener(tfb, nav)

    def spin(sec):
        end = time.time() + sec
        while time.time() < end:
            rclpy.spin_once(nav, timeout_sec=0.05)

    def slam_pose():
        try:
            t = tfb.lookup_transform("map", "base_footprint", Time())
        except Exception:
            return None
        q = t.transform.rotation
        return [t.transform.translation.x, t.transform.translation.y, 2 * math.atan2(q.z, q.w)]

    t_wall0 = time.time()
    nav.waitUntilNav2Active(localizer="robot_localization")
    while slam_pose() is None and time.time() - t_wall0 < 120:
        spin(0.5)
    if slam_pose() is None:
        raise SystemExit("no map -> base_footprint transform (slam_toolbox not localized)")
    spin(2.0)

    def occupied_cells():
        g = grid.get("msg")
        return int((np.asarray(g.data) >= 65).sum()) if g is not None else 0

    def robot_in_costmap():
        c, p = grid.get("costmap"), slam_pose()
        if c is None or p is None:
            return False
        ox, oy, res = c.info.origin.position.x, c.info.origin.position.y, c.info.resolution
        return ox <= p[0] < ox + c.info.width * res and oy <= p[1] < oy + c.info.height * res

    t_ready = time.time()
    while (occupied_cells() < a.min_map_cells or not robot_in_costmap()) and time.time() - t_ready < a.ready_timeout:
        spin(0.5)
    cells0 = occupied_cells()
    ready_wait = round(time.time() - t_ready, 1)
    if cells0 < a.min_map_cells or not robot_in_costmap():
        raise SystemExit(f"not ready after {a.ready_timeout:.0f} s: /map occupied cells {cells0} (gate {a.min_map_cells}), robot inside "
                         f"/global_costmap/costmap: {robot_in_costmap()}; NavFn would reject the start pose")
    pose0_err = None
    if gt:
        est = map_to_world(slam_pose(), origin)
        pose0_err = math.hypot(est[0] - gt[-1][1], est[1] - gt[-1][2])

    poses = []
    for w in wps_world:
        m = world_to_map(w, origin)
        ps = PoseStamped()
        ps.header.frame_id = "map"
        # stamp 0 = "latest available TF" when Nav2 transforms the goal; a now-stamped goal can be newer than lagging TF
        ps.pose.position.x, ps.pose.position.y = m[0], m[1]
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(m[2] / 2), math.cos(m[2] / 2)
        poses.append(ps)
    n_gt0 = len(gt)
    t_sim0 = gt[-1][0] if gt else None
    progress, est_log, missed, resends = [], [], [], []
    start_idx, status = 0, None

    def guard_ok():
        return (guard["last"] or {}).get("state") == "ok"
    while True:
        nav.followWaypoints(poses[start_idx:])
        current = 0
        while not nav.isTaskComplete():
            e = slam_pose()
            if e is not None and gt:
                ew = map_to_world(e, origin)
                est_log.append((gt[-1][0], gt[-1][1], gt[-1][2], gt[-1][3], ew[0], ew[1], ew[2]))
            fb = nav.getFeedback()
            if fb is not None:
                current = int(fb.current_waypoint)
                if not progress or progress[-1] != start_idx + current:
                    progress.append(start_idx + current)
            if time.time() - t_wall0 > a.timeout:
                nav.cancelTask()
                break
        status = nav.getResult()
        try:
            res = nav.result_future.result().result
            missed += [start_idx + int(m.index) for m in getattr(res, "missed_waypoints", [])]
        except Exception:
            pass
        guard_cancel = status == TaskResult.CANCELED and not guard_ok() and time.time() - t_wall0 <= a.timeout
        if not guard_cancel or len(resends) >= a.guard_resends:
            break
        # scan_guard cancelled the mission: wait (bounded) for verified-fresh inputs, then resend what is left
        t_w = time.time()
        while not guard_ok() and time.time() - t_w < a.guard_wait and time.time() - t_wall0 < a.timeout:
            spin(0.2)
        resends.append({"from_waypoint": start_idx + current, "guard_wait_wall_s": round(time.time() - t_w, 1),
                        "guard_ok": guard_ok(), "sim_t": gt[-1][0] if gt else None})
        if not guard_ok():
            break
        start_idx += current
    spin(1.0)
    # Never substitute a pre-goal sample if the evaluation stream stopped.
    run = np.asarray(gt[n_gt0:], dtype=float).reshape((-1, 4))
    end_est = slam_pose()
    final = run[-1] if len(run) else None
    evidence = mission_evidence(run, wps_world, a.tolerance, status == TaskResult.SUCCEEDED, missed, cols[0])
    est_w = map_to_world(end_est, origin) if end_est else None
    el = np.array(est_log) if est_log else np.zeros((0, 7))
    loc_err = np.hypot(el[:, 4] - el[:, 1], el[:, 5] - el[:, 2]) if len(el) else np.zeros(0)
    out = {
        "robot": a.robot, "phase": a.phase, "map_origin_world": origin, "waypoints_world": wps_world,
        "nav2_result": str(status).split(".")[-1], "missed_waypoints": missed,
        **evidence,
        "sim_time_s": round(float(final[0] - t_sim0), 2) if t_sim0 is not None and final is not None else None,
        "wall_time_s": round(time.time() - t_wall0, 1),
        "scan_stream": scan_stream_stats([x[0] for x in scans if x[0] >= (t_sim0 or 0)], [x[1] for x in scans if x[0] >= (t_sim0 or 0)]),
        "scan_guard": {"final": guard["last"], "transitions": guard["transitions"], "mission_resends": resends,
                       "note": "stale /scan or SLAM input -> collision_monitor stop + goal cancel; resend only after state ok"},
        "map_occupied_cells_at_start": cells0,
        "ready_wait_s": ready_wait,
        "slam_pose_error_start_m": round(pose0_err, 3) if pose0_err is not None else None,
        "slam_pose_error_end_m": round(math.hypot(est_w[0] - final[1], est_w[1] - final[2]), 3) if est_w is not None and final is not None else None,
        "slam_pose_error_during_run_m": ({"median": round(float(np.median(loc_err)), 3), "p95": round(float(np.percentile(loc_err, 95)), 3),
                                          "max": round(float(loc_err.max()), 3), "samples": int(len(loc_err))} if len(loc_err) else None),
        "slam_yaw_error_end_rad": round(abs(math.atan2(math.sin(est_w[2] - final[3]), math.cos(est_w[2] - final[3]))), 3) if est_w is not None and final is not None else None,
    }
    if a.phase == "mapping" and a.save_map:
        from slam_toolbox.srv import SerializePoseGraph, SaveMap
        from std_msgs.msg import String
        prefix = str(Path(a.save_map).resolve())
        Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        for srv_t, name, req in ((SerializePoseGraph, "/slam_toolbox/serialize_map", SerializePoseGraph.Request(filename=prefix)),
                                 (SaveMap, "/slam_toolbox/save_map", SaveMap.Request(name=String(data=prefix)))):
            cli = nav.create_client(srv_t, name)
            cli.wait_for_service(timeout_sec=10.0)
            fut = cli.call_async(req)
            rclpy.spin_until_future_complete(nav, fut, timeout_sec=30.0)
            out[f"saved_{name.split('/')[-1]}"] = fut.result() is not None
        out["map_prefix"] = prefix
    spin(1.0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if "msg" in grid:
        g = grid["msg"]
        arr = np.array(g.data, np.int16).reshape(g.info.height, g.info.width)
        oq = g.info.origin.orientation
        occ_map = occupied_points(arr, g.info.resolution, [g.info.origin.position.x, g.info.origin.position.y], 2 * math.atan2(oq.z, oq.w))
        c, s = math.cos(origin[2]), math.sin(origin[2])
        occ_world = np.stack([origin[0] + c * occ_map[:, 0] - s * occ_map[:, 1], origin[1] + s * occ_map[:, 0] + c * occ_map[:, 1]], 1)
        if a.score_map == "test_world":
            out["map"] = map_accuracy(occ_world, default_lab())
        np.savez_compressed(str(Path(a.out).with_suffix(".npz")), grid=arr, resolution=g.info.resolution,
                            origin=[g.info.origin.position.x, g.info.origin.position.y, 2 * math.atan2(oq.z, oq.w)],
                            map_origin_world=origin, trajectory=run, waypoints=np.array(wps_world), estimate=el)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, allow_nan=False))
    print(json.dumps(out, allow_nan=False))
    nav.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
