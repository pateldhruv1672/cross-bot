"""Unit tests for crossbot/nav_stack (no ROS needed). The ROS end-to-end run is crossbot/nav_stack/run_e2e.py."""
import math
import numpy as np
import pytest

from crossbot.nav_stack import params
from crossbot.nav_stack.metrics import map_accuracy, map_to_world, occupied_points, path_length, waypoint_report, world_to_map
from crossbot.nav_stack.profiles import ROBOTS, footprint_polygon, profile, quat_xyzw, rpy_matrix, sensor_in_footprint
from crossbot.nav_stack.world import (LAB_X, LAB_Y, Box, Plant, Sensors, default_lab, footprint_collides, lidar_directions,
                                      raycast)


def test_generated_params_are_current():
    for r in ROBOTS:
        assert params.stale(r) == [], "run: python -m crossbot.nav_stack.params --write"


def test_profiles_match_task_geometry():
    go2, g1 = profile("go2"), profile("g1")
    fp = np.array(go2["footprint"])
    assert np.ptp(fp[:, 0]) == pytest.approx(0.70) and np.ptp(fp[:, 1]) == pytest.approx(0.31)
    assert g1["robot_radius"] == pytest.approx(0.30)
    assert params.nav2(g1)["controller_server"]["ros__parameters"]["FollowPath"]["plugin"].endswith("RegulatedPurePursuitController")
    assert params.nav2(go2)["controller_server"]["ros__parameters"]["FollowPath"]["motion_model"] == "Omni"
    assert g1["lidar"]["frame"] == "mid360_link" and g1["topics"]["cloud"] == "/livox/lidar"
    assert go2["topics"]["cloud"] == "/utlidar/cloud"
    # G1 MID-360 ~1.18 m above the floor, Go2 L1 ~0.27 m, pointing mostly down (inverted mount)
    assert sensor_in_footprint(g1, "lidar")[2, 3] == pytest.approx(1.18, abs=0.01)
    T = sensor_in_footprint(go2, "lidar")
    assert T[2, 3] == pytest.approx(0.273, abs=0.002) and T[2, 2] < -0.9


def test_global_costmap_always_contains_the_robot():
    # regression (Isaac Go2 pilot): a static-layer-sized global costmap left the robot outside the map bounds
    for r in ROBOTS:
        g = params.nav2(profile(r))["global_costmap"]["global_costmap"]["ros__parameters"]
        assert g["rolling_window"] is True and g["width"] >= 20 and g["height"] >= 20
        assert "static_layer" in g["plugins"] and g["track_unknown_space"] is True


def test_rotation_helpers():
    R = rpy_matrix([0.1, -0.4, 2.0])
    assert np.allclose(R @ R.T, np.eye(3)) and np.linalg.det(R) == pytest.approx(1.0)
    q = quat_xyzw(rpy_matrix([0, 0, 0.7]))
    assert np.allclose(q, [0, 0, math.sin(0.35), math.cos(0.35)])


def test_raycast_walls_floor_and_obstacles():
    boxes = np.array([b.as_row() for b in default_lab()])
    o = np.array([1.0, 1.0, 1.0])
    d = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, -1], [0, 0, 1], [1, 0, 0]], float)
    r = raycast(o, d, boxes)
    assert r[0] == pytest.approx(1.0) and r[1] == pytest.approx(1.0) and r[2] == pytest.approx(1.0) and r[3] == pytest.approx(2.0)
    assert r[4] == pytest.approx(LAB_X - 1.0)
    # along y = 3.3 at 1 m height the pillar (x 3.8..4.2) is the first hit
    r2 = raycast(np.array([1.0, 3.3, 1.0]), np.array([[1.0, 0, 0]]), boxes)
    assert r2[0] == pytest.approx(2.8)
    # a ray above the 1.4 m counter passes it
    r3 = raycast(np.array([5.0, 3.0, 1.6]), np.array([[1.0, 0, 0]]), boxes)
    assert r3[0] == pytest.approx(LAB_X - 5.0)


def test_lidar_patterns_and_sensor_points():
    for r in ROBOTS:
        p = profile(r)
        d = lidar_directions(p["lidar"], np.random.default_rng(0))
        assert np.allclose(np.linalg.norm(d, axis=1), 1.0) and len(d) == p["lidar"]["points_per_frame"]
        el = np.degrees(np.arcsin(d[:, 2]))
        lo, hi = p["lidar"]["fov_elevation_deg"]
        assert el.min() >= lo - 1e-6 and el.max() <= hi + 1e-6
        assert not np.allclose(d, lidar_directions(p["lidar"], np.random.default_rng(1)))   # non-repetitive
        s = Sensors(p, seed=1)
        pl = Plant(limits=p["limits"], tau=0.2, x=3.0, y=2.0)
        pts = s.lidar_points(pl, np.array([b.as_row() for b in default_lab()]))
        rng = np.linalg.norm(pts, axis=1)
        assert len(pts) > 0.5 * len(d)
        assert rng.min() >= p["lidar"]["range_min"] - 0.1 and rng.max() <= p["lidar"]["range_max"] + 0.1


def test_plant_tracks_and_respects_limits():
    p = profile("go2")
    pl = Plant(limits=p["limits"], tau=p["sim"]["tracking_tau"])
    for _ in range(250):
        pl.set_cmd(5.0, 0.0, 0.0)
        pl.step(0.02)
    assert pl.v[0] == pytest.approx(p["limits"]["vx"][1], abs=1e-3)
    assert pl.x == pytest.approx(0.6 * 5.0, abs=0.35)
    for _ in range(100):
        pl.step(0.02)        # no command -> 0.5 s timeout -> decays to zero
    assert abs(pl.v[0]) < 1e-3


def test_footprint_collision():
    boxes = [Box("b", 2.0, -0.5, 3.0, 0.5, 1.0)]
    poly = footprint_polygon(profile("go2"))
    assert footprint_collides(poly, 1.70, 0.0, 0.0, boxes) == ["b"]
    assert footprint_collides(poly, 1.60, 0.0, 0.0, boxes) == []
    assert footprint_collides(footprint_polygon(profile("g1")), 1.75, 0.0, 0.0, boxes) == ["b"]


def test_frame_conversions_and_metrics():
    origin = [1.0, 2.0, 0.5]
    w = [4.0, 3.0, 1.0]
    assert np.allclose(map_to_world(world_to_map(w, origin), origin), w)
    assert path_length(np.array([[0, 0], [3, 4], [3, 5]])) == pytest.approx(6.0)
    rep = waypoint_report(np.array([[0, 0], [1, 0], [2, 0], [2, 1]]), np.array([[1, 0.1], [2, 1]]), 0.2)
    assert [r["reached"] for r in rep] == [True, True]


def test_map_accuracy_on_perfect_and_shifted_maps():
    boxes = default_lab()
    res = 0.05
    nx, ny = int(14 / res), int(8 / res)
    xs = -0.5 + (np.arange(nx) + 0.5) * res
    ys = -0.5 + (np.arange(ny) + 0.5) * res
    X, Y = np.meshgrid(xs, ys)
    from crossbot.nav_stack.world import surface_distance
    occ = (surface_distance(X.ravel(), Y.ravel(), boxes) < 0.03).reshape(ny, nx).astype(np.int16) * 100
    pts = occupied_points(occ, res, [-0.5, -0.5])
    good = map_accuracy(pts, boxes)
    assert good["cell_error_median_m"] < 0.03 and good["outline_coverage"] > 0.95
    bad = map_accuracy(pts + [0.3, 0.0], boxes)
    assert bad["cells_within_fraction"] < good["cells_within_fraction"]


def test_shared_map_contract():
    from crossbot.nav_stack.shared import merge_params, navigation_params, slam_params, start_pose
    with pytest.raises(ValueError): merge_params({"go2":[0,0,0]})
    with pytest.raises(ValueError): start_pose("nan,0,0")
    p = merge_params({"go2":[.5,1.7,0],"g1":[3,2,1.57]})
    assert p["world_frame"] == "world" and p["known_init_poses"] is True
    assert p["/go2/map_merge/init_pose_x"] == .5
    for robot in ("go2","g1"):
        s = slam_params(robot)
        assert s["mode"] == "mapping" and "map_file_name" not in s
        assert s["scan_topic"] == f"/{robot}/scan"
        assert s["map_frame"] == f"{robot}/map"
        n = navigation_params(robot)
        glob = n["global_costmap"]["global_costmap"]["ros__parameters"]
        assert glob["global_frame"] == "world"
        assert glob["static_layer"]["map_topic"] == "/map"
        assert glob["robot_base_frame"] == f"{robot}/base_footprint"
        assert glob["rolling_window"] is True
        assert n["local_costmap"]["local_costmap"]["ros__parameters"]["global_frame"] == f"{robot}/odom"
        assert n["bt_navigator"]["ros__parameters"]["odom_topic"] == f"/{robot}/odometry/filtered"


@pytest.mark.parametrize("trajectory,collisions", [([],None), ([],0), ([[1,1,0,0]],None)])
def test_missing_mission_evidence_is_not_success(trajectory, collisions):
    from crossbot.nav_stack.metrics import mission_evidence
    import json
    result=mission_evidence(trajectory, [[1,0,0]], .25, True, [], collisions)
    assert result["success"] is False
    assert result["verification"] == "unverified"
    assert result["navigation_action_succeeded"] is True
    assert result["collisions"] == collisions
    if not trajectory:
        assert result["final_position_error_m"] is None
        assert result["waypoints"][0]["reached"] is None
    json.dumps(result, allow_nan=False)


def test_mission_success_requires_measured_arrival_and_collision_count():
    from crossbot.nav_stack.metrics import mission_evidence
    run=[[0,0,0,0],[1,1,0,0]]
    good=mission_evidence(run,[[1,0,0]],.25,True,[],0)
    assert good["success"] is True and good["verification"] == "passed"
    assert good["ground_truth_samples"] == 2 and good["path_length_m"] == 1.
    assert mission_evidence(run,[[1,0,0]],.25,True,[],1)["verification"] == "failed"
    assert mission_evidence(run,[[1,0,0]],.25,True,[0],0)["verification"] == "failed"
    assert mission_evidence(run,[[2,0,0]],.25,True,[],0)["verification"] == "failed"
    with pytest.raises(ValueError):mission_evidence(run,[],.25,True,[],0)


def test_slam_tf_is_not_restamped_and_scan_gap_stats():
    from crossbot.nav_stack.metrics import scan_stream_stats
    for r in ROBOTS:
        for mode in ("mapping", "localization"):
            q = params.slam(profile(r), mode)["slam_toolbox"]["ros__parameters"]
            # restamp_tf would stamp map->odom with now + timeout and hide a scan gap (stale pose used as fresh)
            assert q["restamp_tf"] is False and q["transform_timeout"] >= params.SCAN_STALE_STOP_S
    st = [0.0, 0.1, 0.2, 1.2, 1.3]
    s = scan_stream_stats(st, [x + 0.05 for x in st])
    assert s["messages"] == 5 and s["max_gap_s"] == 1.0 and s["gaps_over_0p5s"] == 1 and s["lag_p50_s"] == 0.05
    assert scan_stream_stats([], [])["max_gap_s"] is None
    with pytest.raises(ValueError): scan_stream_stats([0, 1], [0])


def test_collision_monitor_stops_on_stale_scan_for_both_robots():
    from crossbot.nav_stack.params import NAV2_NODES
    from crossbot.nav_stack.shared import navigation_params
    assert "collision_monitor" in NAV2_NODES
    for r in ROBOTS:
        n = params.nav2(profile(r))
        c = n["collision_monitor"]["ros__parameters"]
        assert c["cmd_vel_in_topic"] == "cmd_vel_smoothed" and c["cmd_vel_out_topic"] == "cmd_vel"
        assert 0 < c["source_timeout"] <= 0.5 and c["scan"]["source_timeout"] == c["source_timeout"]
        assert c["observation_sources"] == ["scan", "slam_alive"] and c["scan"]["topic"] == "/scan"
        hb = c["slam_alive"]
        assert hb["type"] == "range" and hb["topic"] == "scan_guard/heartbeat" and hb["source_timeout"] == c["source_timeout"]
        assert c[c["polygons"][0]]["action_type"] == "stop"
        # the guard must trip no later than Nav2's own map->odom lookups would fail
        assert c["source_timeout"] <= params.slam(profile(r), "mapping")["slam_toolbox"]["ros__parameters"]["transform_timeout"]
        s = navigation_params(r)["collision_monitor"]["ros__parameters"]
        assert s["scan"]["topic"] == f"/{r}/scan" and s["base_frame_id"] == f"{r}/base_footprint" and s["odom_frame_id"] == f"{r}/odom"
        assert s["slam_alive"]["topic"] == "scan_guard/heartbeat"          # relative: /<r>/scan_guard/heartbeat
        g = params.scan_guard(r)
        assert g["map_frame"] == f"{r}/map" and g["odom_frame"] == f"{r}/odom" and g["scan_topic"] == f"/{r}/scan"
        assert g["base_frame"] == f"{r}/base_footprint" and g["stale_after_s"] == c["source_timeout"]
    g = params.scan_guard()
    assert (g["map_frame"], g["odom_frame"], g["scan_topic"], g["base_frame"]) == ("map", "odom", "/scan", "base_footprint")


def _guard(**kw):
    from crossbot.nav_stack.scan_guard import GuardConfig, StaleScanGuard
    return StaleScanGuard(GuardConfig(**kw))


def _feed(g, t, scan=True, slam=True, lag=0.1):
    """One 10 Hz tick: a scan stamped t - lag; slam_toolbox took it (map->odom = stamp + transform_timeout)."""
    if scan:
        g.on_scan(t - lag)
    if slam:
        g.on_map_odom(t - lag + g.cfg.slam_transform_timeout_s)
    return g.evaluate(t)


def test_scan_guard_waits_for_data_then_ok():
    g = _guard()
    s = g.evaluate(1.0)
    assert s["state"] == "waiting" and not s["fresh"] and g.must_cancel() and g.heartbeat_stamp() is None
    g.on_scan(1.0)
    assert g.evaluate(1.05)["state"] == "waiting" and g.heartbeat_stamp() is None   # no SLAM input verified yet
    s = _feed(g, 1.1)
    assert s["state"] == "ok" and s["transition"] == "ready" and not g.must_cancel()
    assert g.heartbeat_stamp() == pytest.approx(1.0)


def test_scan_guard_scan_gap_stops_cancels_and_resumes_with_hysteresis():
    g = _guard(stale_after_s=0.5, resume_after_s=1.0)
    t = 1.0
    while t < 3.0:
        assert _feed(g, t)["state"] == "ok"; t = round(t + 0.1, 3)
    hb_before = g.heartbeat_stamp()
    states = []
    while t < 4.0:                       # lidar dropout for 1 s
        states.append(_feed(g, t, scan=False, slam=False)); t = round(t + 0.1, 3)
    first_stale = next(s for s in states if s["state"] == "stale")
    assert first_stale["transition"] == "stale" and "/scan stale" in first_stale["reason"]
    assert first_stale["t"] - (hb_before) <= 0.5 + 0.1 + 1e-9          # tripped within one tick of the 0.5 s limit
    assert g.must_cancel() and g.heartbeat_stamp() == hb_before        # heartbeat ages -> collision_monitor STOP
    back = []
    while t < 5.5:
        back.append(_feed(g, t)); t = round(t + 0.1, 3)
    rec = [s for s in back if s["transition"] == "recovered"]
    assert len(rec) == 1 and rec[0]["t"] >= 4.0 + 1.0 - 1e-9            # only after 1 s of continuous freshness
    assert all(s["state"] == "stale" for s in back if s["t"] < 4.0 + 1.0 - 1e-9)
    assert g.stale_events == 1 and g.stale_time_s > 1.0
    assert [e["transition"] for e in g.events] == ["ready", "stale", "recovered"]


def test_scan_guard_catches_slam_stall_while_scan_flows():
    """Scans keep arriving on /scan but slam_toolbox takes none (tf filter drop / callback blocked): still a stop."""
    g = _guard()
    for k in range(10):
        _feed(g, 1.0 + 0.1 * k)
    t, s = 2.0, None
    for k in range(8):
        s = _feed(g, t, scan=True, slam=False); t = round(t + 0.1, 3)
    assert s["state"] == "stale" and "slam_toolbox input stale" in s["reason"] and "/scan stale" not in s["reason"]
    assert s["scan_age_s"] == pytest.approx(0.1)
    assert g.heartbeat_stamp() == pytest.approx(g.slam_stamp)          # the older stamp drives collision_monitor


def test_scan_guard_fails_closed_on_restamped_map_odom():
    g = _guard()
    for k in range(10):
        _feed(g, 1.0 + 0.1 * k)
    # restamp_tf: map->odom = now + timeout, i.e. SLAM claims a scan newer than any published one
    g.on_map_odom(1.95 + g.cfg.slam_transform_timeout_s)
    s = g.evaluate(1.95)
    assert s["state"] == "stale" and "restamp_tf" in s["reason"] and g.heartbeat_stamp() is None and g.must_cancel()


def test_scan_guard_heartbeat_message_is_inside_range_span():
    from types import SimpleNamespace
    from crossbot.nav_stack.scan_guard import heartbeat_range

    class R(SimpleNamespace):
        def __init__(self):
            super().__init__(header=SimpleNamespace(stamp=None, frame_id=None))
    m = heartbeat_range(R, 12.3456789, "base_footprint", time_cls=lambda sec, nanosec: SimpleNamespace(sec=sec, nanosec=nanosec))
    assert m.min_range <= m.range <= m.max_range and m.range >= 10.0      # far outside every stop polygon
    assert m.header.stamp.sec == 12 and abs(m.header.stamp.nanosec - 345678900) <= 1 and m.header.frame_id == "base_footprint"


def test_scan_link_attribution_finds_the_first_losing_stage():
    from crossbot.nav_stack.scan_link_probe import analyze, attribute_gaps
    t = [round(0.1 * k, 3) for k in range(100)]                    # 10 Hz, sim 0..9.9
    pub = [x for x in t]
    cloud = [x for x in t if not 2.0 <= x < 3.0]                  # transport loss 2..3
    scan = [x for x in cloud if not 5.0 <= x < 6.0]               # pointcloud_to_laserscan loss 5..6
    slam = [x for x in scan if not 7.0 <= x < 8.0]                # slam_toolbox took none 7..8
    pub_sim_gap = [x for x in pub if not 0.5 <= x < 1.5]          # simulator published nothing 0.5..1.5
    g = attribute_gaps([x for x in slam if not 0.5 <= x < 1.5], scan, cloud, pub_sim_gap)
    assert [x["stage"] for x in g] == ["sim_not_publishing", "transport", "laserscan", "slam_consumption"]
    assert all(x["gap_s"] > 0.5 for x in g) and g[1]["clouds_published"] == 10 and g[1]["clouds_received"] == 0
    rec = {"clock_sim": [0.01 * k for k in range(1000)], "clock_wall": [0.02 * k for k in range(1000)], "cloud_stamp": cloud,
           "cloud_recv_sim": [x + 0.05 for x in cloud], "cloud_recv_wall": [100 + 2 * x for x in cloud], "scan_stamp": scan,
           "scan_recv_sim": [x + 0.08 for x in scan], "slam_stamp": slam, "slam_recv_sim": [x + 0.1 for x in slam]}
    res = analyze(rec, [{"stamp": x, "wall": 50 + 2 * x, "publish_s": 0.001} for x in pub])
    assert res["rtf_from_clock"] == 0.5 and res["transport"]["lost"] == 10 and res["transport"]["lost_fraction"] == 0.1
    assert res["scan"]["lag_p50_s"] == 0.08 and res["slam_input"]["gaps_over"] == 3 and res["transport"]["relative_wall_delay_max_s"] == 0.0
    assert [x["stage"] for x in res["slam_input_gaps"]] == ["transport", "laserscan", "slam_consumption"]


def test_scan_guard_rejects_future_stamps_without_being_poisoned():
    """live7: one map->odom stamped 419.5 s arrived while the simulation clock was near 0; keeping the maximum made the
    guard fail closed for the whole run. Future stamps are rejected (brief fail-closed), latest-wins otherwise."""
    g = _guard()
    for k in range(10):
        _feed(g, 1.0 + 0.1 * k)
    g.on_map_odom(419.5, now=1.95)                                    # foreign / previous-session publisher
    s = g.evaluate(1.95)
    assert g.future_rejected == 1 and s["state"] == "stale" and "ahead of the clock" in s["reason"]
    t = 2.0
    while t < 4.2:
        g.on_scan(t - 0.1, now=t); g.on_map_odom(t - 0.1 + 0.5, now=t); s = g.evaluate(t); t = round(t + 0.1, 3)
    assert s["state"] == "ok" and g.slam_stamp < 5.0                   # recovered; the bogus stamp was never kept
    g.on_scan(0.05, now=0.1); g.on_map_odom(0.55, now=0.1)               # simulator restarted: clock went back
    assert g.scan_stamp == 0.05 and g.slam_stamp == pytest.approx(0.05)


def test_scan_link_transport_on_scan_when_no_cloud_crosses():
    from crossbot.nav_stack.scan_link_probe import analyze
    t = [round(0.1 * k, 3) for k in range(50)]
    scan = [x for x in t if not 2.0 <= x < 2.6]
    rec = {"clock_sim": [0.01 * k for k in range(500)], "clock_wall": [0.03 * k for k in range(500)], "scan_stamp": scan,
           "scan_recv_sim": [x + 0.05 for x in scan], "scan_recv_wall": [9 + 3 * x for x in scan], "slam_stamp": scan,
           "slam_recv_sim": [x + 0.06 for x in scan]}
    res = analyze(rec, [{"stamp": x, "wall": 1 + 3 * x, "publish_s": 0.0, "msg": "scan"} for x in t])
    assert res["transport_topic"] == "scan" and res["transport"]["lost"] == 6 and res["slam_input_gaps"][0]["stage"] == "transport"


def test_sim_surrogate_overlay_is_separate_and_only_relaxes_the_sim_goal_approach():
    from crossbot.nav_stack.params import SIM_SURROGATE_OVERLAY, generate
    files = generate("go2")
    assert "nav2_sim_surrogate.yaml" in files and "nav2_sim_surrogate.yaml" not in generate("g1")
    assert files["nav2_sim_surrogate.yaml"].startswith("# SIM-ONLY")
    shared = params.nav2(profile("go2"))
    assert shared["controller_server"]["ros__parameters"]["general_goal_checker"]["yaw_goal_tolerance"] == 0.3   # shared unchanged
    assert shared["controller_server"]["ros__parameters"]["FollowPath"]["vx_min"] < 0
    o = SIM_SURROGATE_OVERLAY
    assert set(o) == {"controller_server", "velocity_smoother"}
    fp = o["controller_server"]["ros__parameters"]["FollowPath"]
    assert fp["vx_min"] == 0.0 and 0.25 <= fp["vx_max"] <= 0.3 and fp["wz_max"] >= 0.3      # above the measured minima
    xy = o["controller_server"]["ros__parameters"]["general_goal_checker"]["xy_goal_tolerance"]
    # estimate-based arrival must sit inside the ground-truth evaluation tolerance at the measured SLAM error p95 (live8)
    assert xy + params.LIVE8_SLAM_ERR_P95_M < params.SIM_EVAL_TOLERANCE_M and xy == 0.15
    assert xy > 0.25 / 20.0                                            # > one 20 Hz controller step at the 0.25 m/s minimum
    # nothing in the overlay touches the safety chain (collision_monitor, scan guard, slam)
    assert "collision_monitor" not in o and "slam_toolbox" not in o


def test_scan_guard_previous_session_slam_republishing_keeps_it_closed_until_it_stops():
    """Mechanism behind live7's 419.5 s map->odom: a slam_toolbox left over from an earlier simulation keeps republishing
    its last map->odom (last scan + 0.5 s) at 50 Hz; after the simulator restarts at t = 0 that stamp is ahead of the clock.
    The guard must stay closed while such messages arrive and recover once they stop (or never trust it)."""
    g = _guard()
    t = 1.0
    states = []
    while t < 4.0:
        g.on_scan(t - 0.1, now=t); g.on_map_odom(t - 0.1 + 0.5, now=t)
        if t < 2.5:
            g.on_map_odom(419.5, now=t)                                   # orphan from the previous session
        states.append(g.evaluate(t)); t = round(t + 0.1, 3)
    assert all(s["state"] != "ok" for s in states if s["t"] < 2.5)
    assert states[-1]["state"] == "ok" and g.slam_stamp < 5.0 and g.future_rejected == 15


def test_ordered_waypoint_report_strict_order_and_out_of_order_visits():
    from crossbot.nav_stack.metrics import mission_evidence, ordered_waypoint_report
    # live8-like: pass wp2 (1,-1) first, then reach wp1 (1,0), then stop 0.27 m short of wp2
    traj = np.array([[0, 0, 0], [1, 1, -1], [2, 0.5, -0.5], [3, 1, 0], [4, 1, -0.5], [5, 1, -0.73]], float)
    traj = np.c_[traj, np.zeros(len(traj))]
    rep = ordered_waypoint_report(traj, np.array([[1, 0], [1, -1]]), 0.25)
    assert rep[0]["reached"] and rep[0]["t_reached"] == 3.0
    assert not rep[1]["reached"] and rep[1]["min_dist"] == pytest.approx(0.27) and rep[1]["visited_out_of_order_only"]
    assert rep[1]["reached_any_order"] and rep[1]["t_closest_any"] == 1.0
    ev = mission_evidence(traj, [[1, 0, 0], [1, -1, 0]], 0.25, True, [], 0)
    assert ev["verification"] == "failed" and not ev["waypoints_in_order"]           # Nav2 SUCCEEDED is not enough
    ok = np.c_[np.array([[0, 0, 0], [1, 1, 0], [2, 1, -1]], float), np.zeros(3)]
    ev = mission_evidence(ok, [[1, 0, 0], [1, -1, 0]], 0.25, True, [], 0)
    assert ev["verification"] == "passed" and ev["waypoints_in_order"]
    # a never-reached earlier waypoint makes later arrivals not in order
    rep = ordered_waypoint_report(np.c_[np.array([[0, 5, 5], [1, 1, -1]], float), np.zeros(2)], np.array([[1, 0], [1, -1]]), 0.25)
    assert not rep[0]["reached"] and not rep[1]["reached"] and rep[1]["visited_out_of_order_only"]

