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


def test_slam_restamps_tf_and_scan_gap_stats():
    from crossbot.nav_stack.metrics import scan_stream_stats
    for r in ROBOTS:
        for mode in ("mapping", "localization"):
            q = params.slam(profile(r), mode)["slam_toolbox"]["ros__parameters"]
            assert q["restamp_tf"] is True and q["transform_timeout"] >= 0.5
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
        assert c["observation_sources"] == ["scan"] and c["scan"]["topic"] == "/scan"
        assert c[c["polygons"][0]]["action_type"] == "stop"
        # restamped SLAM TF must never outlive the scan guard
        assert c["source_timeout"] <= params.slam(profile(r), "mapping")["slam_toolbox"]["ros__parameters"]["transform_timeout"]
        s = navigation_params(r)["collision_monitor"]["ros__parameters"]
        assert s["scan"]["topic"] == f"/{r}/scan" and s["base_frame_id"] == f"{r}/base_footprint" and s["odom_frame_id"] == f"{r}/odom"
