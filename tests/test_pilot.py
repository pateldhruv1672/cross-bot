"""Tests for crossbot/pilot (no Isaac): release gate, fall monitor, stop request, schedules, map pre-flight, recorder +
preview video, metrics, command inbox, live state, workstream status.

Run: env -u PYTHONPATH .venv_crossbot/bin/python -m pytest -q -p no:cacheprovider tests/test_pilot.py
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from crossbot.pilot import lidar_stats as LS
from crossbot.pilot import hooks as HK, metrics as MT, preflight as PF, recorder as RC, safety as SF, schedule as SC  # noqa: E402


# ------------------------------------------------------------------ safety
def run_gate(gate, n, err=0.01, qd=0.1, tilt=0.5, finite=True, t0=0.0):
    st = None
    for i in range(n):
        st = gate.update(t0 + i * 0.02, finite, np.zeros(12) + err, np.zeros(12), np.zeros(29) + qd, tilt)
    return st


def test_gate_never_ready_before_min_ticks_then_ready():
    g = SF.ReleaseGate(min_ticks=25)
    assert run_gate(g, 24) == "waiting"
    assert run_gate(g, 1, t0=0.48) == "ready"
    assert "consecutive" in g.reason


def test_gate_resets_on_bad_tick_and_times_out():
    g = SF.ReleaseGate(min_ticks=10, timeout_s=1.0)
    run_gate(g, 9)
    run_gate(g, 1, err=0.5, t0=0.18)            # one bad tick resets the count
    assert g.good == 0 and g.state == "waiting"
    assert run_gate(g, 60, err=0.5, t0=0.2) == "failed"
    assert "not ready" in g.reason


def test_gate_fails_on_nonfinite_and_latches():
    g = SF.ReleaseGate()
    assert run_gate(g, 3) == "waiting"
    assert g.update(0.1, False, np.zeros(12), np.zeros(12), np.zeros(29), 0.0) == "failed"
    assert run_gate(g, 50) == "failed"           # never becomes ready afterwards
    g2 = SF.ReleaseGate()
    q = np.zeros(12); q[3] = np.nan
    assert g2.update(0.0, True, q, np.zeros(12), np.zeros(29), 0.0) == "failed"


def test_gate_rejects_tilt_and_speed():
    g = SF.ReleaseGate(min_ticks=5, timeout_s=0.5)
    assert run_gate(g, 40, tilt=20.0) == "failed"
    g = SF.ReleaseGate(min_ticks=5, timeout_s=0.5)
    assert run_gate(g, 40, qd=3.0) == "failed"


def test_fall_monitor_latches():
    f = SF.FallMonitor("go2", **SF.GO2_FALL)
    assert not f.check(0.0, 0.32, 3.0)
    assert f.check(1.0, 0.10, 3.0) and f.fell_at == 1.0
    assert f.check(2.0, 0.32, 0.0) and f.fell_at == 1.0
    f = SF.FallMonitor("g1", **SF.G1_FALL)
    assert f.check(0.5, 0.74, 60.0) and "tilt" in f.reason
    f = SF.FallMonitor("g1", **SF.G1_FALL)
    assert f.check(0.5, float("nan"), 0.0)


def test_quaternion_helpers():
    a = 0.7
    q = [0.0, 0.0, math.sin(a / 2), math.cos(a / 2)]          # yaw a, xyzw
    assert abs(SF.yaw_from_quat_xyzw(q) - a) < 1e-12 and SF.tilt_deg_from_quat_xyzw(q) < 1e-6
    q = [math.sin(0.3 / 2), 0.0, 0.0, math.cos(0.3 / 2)]      # roll 0.3
    assert abs(SF.tilt_deg_from_quat_xyzw(q) - math.degrees(0.3)) < 1e-9


def test_stop_request_file(tmp_path):
    s = SF.StopRequest(str(tmp_path), grace_s=1.0)
    assert not s.poll(0.0)
    (tmp_path / "STOP").write_text("")
    assert s.poll(2.0) and s.at == 2.0 and not s.finished(2.5) and s.finished(3.0)


# ------------------------------------------------------------------ schedule
def test_schedule_parse_and_lookup():
    s = SC.Schedule("stand:3,walk:4:0.3,turn:2:0:0:-0.5")
    assert s.total == 9.0 and [p.name for p in s.phases] == ["stand", "walk", "turn"]
    p, tin = s.at(4.0)
    assert p.name == "walk" and p.vx == 0.3 and abs(tin - 1.0) < 1e-12
    assert s.at(8.5)[0].wz == -0.5 and s.at(9.0)[0] is None
    for bad in ("", "stand", "stand:0", "stand:-1"):
        with pytest.raises(ValueError):
            SC.parse(bad)
    SC.Schedule(SC.DEFAULT_G1); SC.Schedule(SC.DEFAULT_GO2)


def test_hand_cycle():
    assert SC.hand_grasp(0.0) == "pinch" and SC.hand_grasp(1.3) == "open" and SC.hand_grasp(2.6) == "power" and SC.hand_grasp(9) == "open"


# ------------------------------------------------------------------ preflight
def test_straight_path_clearance_synthetic():
    occ = np.zeros((100, 100), bool)
    occ[60:, :] = True                                          # wall at y >= 3.0 m (res 0.05, origin 0)
    m = {"occupied": occ, "res": 0.05, "origin": [0.0, 0.0]}
    d = PF.straight_path_clearance(m, (2.5, 1.0), math.pi / 2, 5.0, radius=0.3)
    assert 1.6 <= d <= 1.75                                     # 3.0 - 1.0 - 0.3 radius, minus a step
    assert PF.straight_path_clearance(m, (2.5, 1.0), -math.pi / 2, 0.5, radius=0.3) == 0.5


def test_coffee_map_go2_dock_path():
    y = ROOT / "envs/coffee_lab/maps/coffee_lab.yaml"
    if not y.exists():
        pytest.skip("coffee_lab map not present")
    pytest.importorskip("yaml")
    m = PF.load_map(y)
    assert m["occupied"].any() and not m["occupied"].all()
    # a point outside the room is not drivable; from the Go2 dock (0.50, 1.70) facing +y some path is free
    assert PF.straight_path_clearance(m, (-5.0, -5.0), 0.0, 1.0, 0.3) == 0.0
    d = PF.straight_path_clearance(m, (0.5, 1.7), math.pi / 2, 3.0, 0.40)
    assert 0.0 <= d <= 3.0


def test_discs_and_forward_guard():
    m = {"occupied": np.zeros((100, 100), bool), "res": 0.05, "origin": [0.0, 0.0]}
    m2 = PF.with_discs(m, [(2.5, 3.0, 0.3)])
    assert m2["occupied"].sum() > 100 and not m["occupied"].any()
    g = PF.ForwardGuard(m2, radius=0.4, stop_distance=0.3, period_s=0.0)
    vx, _, _, blocked = g.filter(0.0, (2.5, 1.0), math.pi / 2, 0.3, 0.0, 0.0)
    assert vx == 0.3 and not blocked
    vx, vy, wz, blocked = g.filter(1.0, (2.5, 2.1), math.pi / 2, 0.3, 0.1, 0.2)
    assert blocked and vx == 0.0 and vy == 0.1 and wz == 0.2 and len(g.events) == 1
    assert g.filter(1.1, (2.5, 2.1), math.pi / 2, 0.0, 0.0, 0.5)[3] is False      # turning / standing never blocked
    assert g.filter(1.2, (2.5, 2.1), -math.pi / 2, 0.3, 0.0, 0.0)[0] == 0.3          # facing away: free


def test_read_pgm_roundtrip(tmp_path):
    img = (np.arange(12, dtype=np.uint8).reshape(3, 4) * 20)
    p = tmp_path / "x.pgm"
    p.write_bytes(b"P5\n# c\n4 3\n255\n" + img.tobytes())
    assert np.array_equal(PF.read_pgm(p), img)


# ------------------------------------------------------------------ recorder
def test_recorder_frames_states_preview(tmp_path):
    pytest.importorskip("cv2")
    r = RC.EpisodeRecorder(str(tmp_path), {"x": 1})
    for i in range(12):
        rgb = np.full((48, 64, 3), i * 20, np.uint8)
        depth = np.full((48, 64), 1000 + i, np.uint16)
        T = np.eye(4); T[0, 3] = i
        assert r.frame("head", i * 0.1, {"raw": i}, T, process=lambda raw, rgb=rgb, depth=depth: {"rgb": rgb, "depth_mm": depth, "aligned_mm": depth,
                                                                                                      "truth_m": depth.astype(np.float32) / 1000})
        assert r.frame("scene", i * 0.1 + 0.05, {"rgb": rgb})
        r.tick("go2", {"t": i * 0.02, "q": np.arange(3.0), "flag": np.bool_(True)})
    r.event(0.5, "gate_ready", reason="ok")
    r.event(0.6, "guard", t=0.55, kind="x", wall=1)            # colliding keys are kept, not an exception
    r.close()
    idx = RC.read_index(str(tmp_path))
    assert len(idx) == 24 and not r.write_errors
    h = [x for x in idx if x["cam"] == "head"]
    assert set(h[0]["files"]) == {"rgb", "depth", "aligned", "truth"} and h[3]["T_world_optical"][0][3] == 3
    import cv2
    d = cv2.imread(str(tmp_path / "frames" / "head" / h[5]["files"]["depth"]), cv2.IMREAD_UNCHANGED)
    assert d.dtype == np.uint16 and int(d[0, 0]) == 1005
    t = cv2.imread(str(tmp_path / "frames" / "head" / h[5]["files"]["truth"]), cv2.IMREAD_UNCHANGED)
    assert int(t[0, 0]) == 1005
    lines = (tmp_path / "states" / "go2.jsonl").read_text().splitlines()
    assert len(lines) == 12 and json.loads(lines[0])["q"] == [0.0, 1.0, 2.0]
    ev = [json.loads(l) for l in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert ev[1]["kind"] == "guard" and ev[1]["t"] == 0.6 and ev[1]["t_detail"] == 0.55 and ev[1]["kind_detail"] == "x"
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["frames"] == {"head": 12, "scene": 12} and meta["x"] == 1
    pv = RC.build_preview(str(tmp_path), ["scene", "head", "missing"], fps=10, tile=(64, 48))
    assert pv["frames"] >= 11 and (tmp_path / "preview.mp4").stat().st_size > 0 and pv["cams"] == ["scene", "head"]
    cap = cv2.VideoCapture(str(tmp_path / "preview.mp4"))
    ok, fr = cap.read()
    assert ok and fr.shape[1] == 128


def test_recorder_drops_when_full(tmp_path):
    pytest.importorskip("cv2")
    import threading
    gate = threading.Event()
    r = RC.EpisodeRecorder(str(tmp_path), {}, max_queue=2)
    slow = lambda raw: (gate.wait(5), {"rgb": np.zeros((4, 4, 3), np.uint8)})[1]
    res = [r.frame("c", i, {}, process=slow) for i in range(6)]
    gate.set()
    r.close()
    assert res.count(False) >= 1 and r.dropped["c"] == res.count(False)


# ------------------------------------------------------------------ metrics
def test_go2_phase_summary_measures_motion():
    recs = []
    t = 0.0
    x = y = yaw = 0.0
    for i in range(150):                                # 3 s walking +y at 0.3 m/s, then 2 s turning at 0.4 rad/s
        walking = i < 150 and t < 3.0
        recs.append({"t": t, "phase": "walk" if walking else "turn", "cmd": [0.3, 0, 0], "pos": [x, y, 0.3], "yaw": yaw,
                     "lin_vel_b": [0.3, 0.0, 0.0], "ang_vel_b": [0, 0, 0.0], "tilt_deg": 2.0})
        y += 0.3 * 0.02; t += 0.02
    yaw = math.pi / 2
    for i in range(100):
        recs.append({"t": t, "phase": "turn", "cmd": [0, 0, 0.5], "pos": [x, y, 0.3], "yaw": math.atan2(math.sin(yaw), math.cos(yaw)),
                     "lin_vel_b": [0, 0, 0], "ang_vel_b": [0, 0, 0.4], "tilt_deg": 1.0})
        yaw += 0.4 * 0.02; t += 0.02
    for r in recs[:150]:
        r["yaw"] = math.pi / 2
    s = MT.go2_phase_summary(recs)
    assert abs(s["walk"]["forward_m"] - 0.894) < 0.01 and abs(s["walk"]["lateral_m"]) < 1e-9
    assert abs(s["turn"]["yaw_change_deg"] - math.degrees(0.4 * 0.02 * 99)) < 0.2
    assert abs(s["turn"]["yaw_rate_achieved_ratio"] - 0.8) < 0.02 and s["turn"]["meas_wz_steady"] == 0.4


def test_g1_summary():
    recs = [{"t": i * 0.02, "pinned": i < 10, "pos": [1.0, 2.0, 0.74], "tilt_deg": 1.0, "wrist_err_mm": {"left": 5.0, "right": 7.0},
             "tracking": i > 20, "hand_err_rad_max": 0.01, "hand_settled": i > 30} for i in range(50)]
    s = MT.g1_summary(recs)
    assert s["ticks_free"] == 40 and s["right_wrist_err_mm_median"] == 7.0 and s["hand_tracking_err_rad_max"] == 0.01


# ------------------------------------------------------------------ hooks
def test_command_inbox(tmp_path):
    p = tmp_path / "commands.jsonl"
    ib = HK.CommandInbox(str(p))
    ib.poll(0.0)
    with open(p, "w") as f:
        f.write(json.dumps({"robot": "go2", "vx": 0.2, "duration_s": 2, "source": "nav2"}) + "\n")
        f.write("not json\n")
        f.write(json.dumps({"robot": "spot", "vx": 1}) + "\n")
        f.write(json.dumps({"robot": "g1", "wz": 0.3, "duration_s": 99}) + "\n")
        f.write('{"robot": "go2", "vx"')                       # partial line: not consumed yet
    ib.poll(1.0)
    assert ib.accepted == 1 and len(ib.rejected) == 3
    assert ib.command("go2", 2.9)["vx"] == 0.2 and ib.command("go2", 3.0) is None and ib.command("g1", 1.0) is None
    with open(p, "a") as f:
        f.write(': 0.1, "duration_s": 1}\n')
    ib.poll(5.0)
    assert ib.accepted == 2 and ib.command("go2", 5.5)["vx"] == 0.1


def test_live_state_and_status(tmp_path):
    ls = HK.LiveState(str(tmp_path / "live.json"), period_s=1.0)
    assert ls.maybe_write(10.0, {"a": 1}) and not ls.maybe_write(10.5, {"a": 2}) and ls.maybe_write(10.6, {"a": 3}, force=True)
    assert json.loads((tmp_path / "live.json").read_text()) == {"a": 3}
    st = HK.workstream_status(str(ROOT))
    assert set(st) == {"sensors", "nav2", "agents"} and all(v["wired_in_pilot"] is False for v in st.values())


# ------------------------------------------------------------------ lidar
def test_cloud_recording_and_stats(tmp_path):
    pytest.importorskip("cv2")
    r = RC.EpisodeRecorder(str(tmp_path), {})
    T = np.eye(4); T[:3, 3] = [1.0, 2.0, 1.2]
    xyz = np.array([[0.5, 0, -1.19], [0.8, 0, -0.7], [3.0, 0, -0.7], [0, 0, 0.5]], np.float32)   # floor, near chair, far, high
    pw = LS.to_world(xyz, T)
    st = LS.scan_stats(pw, (1.0, 2.0))
    assert st["n"] == 4 and st["floor"] == 1 and st["near_low"] == 1 and abs(st["near_low_min_xy_m"] - 0.8) < 1e-6
    assert r.cloud("g1_mid360", 0.1, {"xyz": xyz, "t_offset_ns": np.arange(4)}, T, info=st)
    r.close()
    idx = [json.loads(l) for l in (tmp_path / "lidar" / "index.jsonl").read_text().splitlines()]
    assert idx[0]["near_low"] == 1 and idx[0]["T_world_sensor"][2][3] == 1.2
    z = np.load(tmp_path / "lidar" / idx[0]["file"])
    assert np.array_equal(z["xyz"], xyz)
    m = {"occupied": np.zeros((40, 40), bool), "res": 0.1, "origin": [0.0, 0.0]}
    out = LS.topdown(tmp_path / "top.png", m, [(pw, (255, 0, 0))], robots=[(1.0, 2.0, (0, 0, 255), "g1")])
    assert (tmp_path / "top.png").stat().st_size > 0 and out["size"] == [240, 240]
    assert LS.scan_stats(np.zeros((0, 3)), (0, 0))["n"] == 0
    import cv2
    occ = np.zeros((40, 40), bool); occ[35:, :] = True                    # obstacle band at high y (rows = y up)
    LS.topdown(tmp_path / "o.png", {"occupied": occ, "res": 0.1, "origin": [0.0, 0.0]}, [(np.array([[2.0, 3.8, 1.0]]), (255, 0, 0))])
    im = cv2.imread(str(tmp_path / "o.png"))
    assert im[5, 120].tolist() == [200, 200, 200] and im[230, 120].tolist() == [255, 255, 255]   # band drawn at the top
    assert im[int(240 - 1 - 3.8 * 60), 120].tolist() == [255, 0, 0]                                # point at y 3.8 inside it


# ------------------------------------------------------------------ memory -> navigation goal
def _memory():
    G = pytest.importorskip("crossbot.memory.graph")
    S = pytest.importorskip("crossbot.memory.spatial")
    return G, S


def test_goal_from_perception_observation_in_memory():
    from crossbot.pilot import goal_resolver as GR
    G, S = _memory()
    g = G.MemoryGraph(None, "test")
    t0 = 1.79e9
    # camera optical frame 1.0 m above (2.0, 3.0), looking down (+z optical = -z map): object 0.9 m in front of it
    Rm = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    q = S.R_to_quat(Rm)
    tf = S.Transform.from_pose("map", "head_d435i_color_optical", [2.0, 3.0, 1.0], q, t0)
    obs = S.ObjectObservation("g1", "head_d435i", t0, "head_d435i_color_optical", [0.0, 0.0, 0.9], "red mug", 0.9,
                              position_std=0.02, extent=[0.08, 0.08, 0.1], entity_id="mug_red", identity_confidence=0.9, model="test")
    out = g.ingest_observation(obs, tf)
    assert out["entity"] == "mug_red" and np.allclose(g.poses["mug_red"].position, [2.0, 3.0, 0.1])
    m = {"occupied": np.zeros((120, 120), bool), "res": 0.05, "origin": [0.0, 0.0]}
    goal = GR.resolve_goal(g.poses, "mug_red", "g1", (5.0, 3.0), m, t0 + 5)
    assert goal.source == "perception" and goal.frame == "map" and goal.age_s == 5.0
    assert abs(math.hypot(goal.x - 2.0, goal.y - 3.0) - goal.standoff_m) < 1e-3 and goal.x > 2.0      # approach from the robot's side
    assert abs(goal.yaw - math.pi) < 0.2                                                             # facing the mug
    ps = goal.as_pose_stamped(t0 + 5)
    assert ps["header"]["frame_id"] == "map" and abs(ps["pose"]["orientation"]["w"] ** 2 + ps["pose"]["orientation"]["z"] ** 2 - 1) < 1e-9
    with pytest.raises(GR.GoalRefused) as e:
        GR.resolve_goal(g.poses, "mug_red", "g1", (5.0, 3.0), m, t0 + 1000)
    assert e.value.rule == "stale"
    with pytest.raises(GR.GoalRefused) as e:
        GR.resolve_goal(g.poses, "mug_red", "g1", (5.0, 3.0), m, t0 - 100)
    assert e.value.rule == "clock"
    with pytest.raises(GR.GoalRefused) as e:
        GR.resolve_goal(g.poses, "teapot", "g1", (5.0, 3.0), m, t0)
    assert e.value.rule == "unknown_entity"
    # a frame without a transform never reaches memory
    with pytest.raises(S.FrameError):
        g.ingest_observation(S.ObjectObservation("g1", "head_d435i", t0, "head_d435i_color_optical", [0, 0, 1], "cup", position_std=0.02))


def test_goal_refuses_layout_prior_unless_allowed_and_walls():
    from crossbot.pilot import goal_resolver as GR
    G, S = _memory()
    g = G.MemoryGraph(None, "test")
    g.add_entity("coffee_machine", "appliance", "coffee machine")
    g.set_layout_pose("coffee_machine", [1.0, 1.0, 0.9], 0.0, std=0.05, extent=[0.3, 0.4, 0.4])
    m = {"occupied": np.zeros((80, 80), bool), "res": 0.05, "origin": [0.0, 0.0]}
    with pytest.raises(GR.GoalRefused) as e:
        GR.resolve_goal(g.poses, "coffee_machine", "g1", (3.0, 3.0), m, 1.79e9)
    assert e.value.rule == "layout_prior_only"
    goal = GR.resolve_goal(g.poses, "coffee_machine", "g1", (3.0, 3.0), m, None, allow_layout=True)
    assert goal.source == "layout" and goal.age_s is None
    walled = {"occupied": np.ones((80, 80), bool), "res": 0.05, "origin": [0.0, 0.0]}
    with pytest.raises(GR.GoalRefused) as e:
        GR.resolve_goal(g.poses, "coffee_machine", "g1", (3.0, 3.0), walled, None, allow_layout=True)
    assert e.value.rule == "no_free_approach"


def test_goal_refuses_possibly_moved_and_uncertain():
    from crossbot.pilot import goal_resolver as GR
    G, S = _memory()
    g = G.MemoryGraph(None, "test")
    t0 = 1.79e9
    g.ingest_observation(S.ObjectObservation("go2", "front", t0, "map", [3.0, 3.0, 0.4], "tray", 0.9, position_std=0.4,
                                             entity_id="tray", identity_confidence=0.9))
    m = {"occupied": np.zeros((140, 140), bool), "res": 0.05, "origin": [0.0, 0.0]}
    with pytest.raises(GR.GoalRefused) as e:
        GR.resolve_goal(g.poses, "tray", "g1", (0.5, 0.5), m, t0 + 1)
    assert e.value.rule == "uncertain"
    g.poses["tray"].status = "possibly_moved"
    with pytest.raises(GR.GoalRefused) as e:
        GR.resolve_goal(g.poses, "tray", "g1", (0.5, 0.5), m, t0 + 1, max_std_m=1.0)
    assert e.value.rule == "possibly_moved"
    g.poses["tray"].status = "missing"
    with pytest.raises(GR.GoalRefused) as e:
        GR.resolve_goal(g.poses, "tray", "g1", (0.5, 0.5), m, t0 + 1, max_std_m=1.0, allow_possibly_moved=True)
    assert e.value.rule == "missing"


def test_perception_to_memory_to_goal_chain(tmp_path):
    """Synthetic RGB-D frame -> real PerceptionPipeline (given 2D detections, no SAM 3) -> memory_ingest.jsonl ->
    MemoryGraph (in-memory, no Neo4j) -> Nav2 goal. Exercises every contract boundary offline."""
    P = pytest.importorskip("crossbot.perception.pipeline")
    T = pytest.importorskip("crossbot.perception.types")
    G, S = _memory()
    from crossbot.pilot import goal_resolver as GR, perception_to_memory as PM
    H, W = 120, 160
    K = T.CameraIntrinsics(100.0, 100.0, W / 2, H / 2, W, H)
    Tm = np.eye(4); Tm[:3, :3] = [[1, 0, 0], [0, -1, 0], [0, 0, -1]]; Tm[:3, 3] = [2.0, 3.0, 1.5]     # looking straight down
    depth = np.full((H, W), 1.5, np.float32)                                                          # floor
    mask = np.zeros((H, W), bool); mask[50:70, 70:90] = True
    depth[mask] = 1.4                                                                                  # 0.1 m box top
    rgb = np.zeros((H, W, 3), np.uint8); rgb[mask] = (200, 30, 30)
    fr = T.RGBDFrame("g1", "g1_head_d435i", 12.5, "sim", rgb, depth, K, Tm, 12.5, map_frame="world",
                     optical_frame="g1_head_d435i_color_optical", source={"pose_source": "pilot_sim_link_pose_at_fetch"})
    det = T.Detection2D("red box", 0.9, (70, 50, 90, 70), mask, "fixture:test", 1, "fixture")
    pipe = P.PerceptionPipeline(cfg=P.PipelineConfig(out_dir=str(tmp_path), save_artifacts=False))
    res = pipe.process(fr, ["red box"], detections=[det])
    assert res["rejected"] is None and res["observations"][0].measured
    recs = list(PM.iter_records(str(tmp_path / "memory_ingest.jsonl")))
    g = G.MemoryGraph(None, "test")
    bad = PM.ingest(g, recs, frame_alias={})                                       # undeclared frame: refused
    assert bad["ingested"] == 0 and any("not declared" in k for k in bad["skipped"])
    bad = PM.ingest(g, recs, frame_alias={"world": "map"})                         # sim clock without epoch: refused
    assert bad["ingested"] == 0 and "sim clock without sim_epoch_unix" in bad["skipped"]
    epoch = 1.7944e9
    ok = PM.ingest(g, recs, frame_alias={"world": "map"}, sim_epoch_unix=epoch)
    assert ok["ingested"] == 1 and not ok["errors"]
    eid = ok["entities"][0]
    est = g.poses[eid]
    assert abs(est.position[0] - 2.0) < 0.05 and abs(est.position[1] - 3.0) < 0.05 and abs(est.position[2] - 0.1) < 0.05
    assert abs(est.last_seen - (epoch + 12.5)) < 1e-6
    m = {"occupied": np.zeros((120, 120), bool), "res": 0.05, "origin": [0.0, 0.0]}
    goal = GR.resolve_goal(g.poses, eid, "g1", (5.0, 3.0), m, epoch + 20.0, label="red box")
    assert goal.source == "perception" and goal.x > 2.0 and abs(goal.y - 3.0) < 0.1 and abs(goal.yaw - math.pi) < 0.1
    assert isinstance(goal.x, float) and json.dumps(goal.to_dict())
