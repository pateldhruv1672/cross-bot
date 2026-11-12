"""Deployment-path contract for the G1 tray skill: perceived inputs only, HAL frame format, memory-sourced goal.

- static: deployment modules import no simulator API and read no authored layout / USD poses
- HAL replay: a head-D435i frame in the episode-contract v1 dict format (rgb + aligned_mm), rendered from a known
  tray pose, goes through HeadFrame.from_hal -> G1TraySkill.perceive_tray (fixture segmenter mask) -> pose error
- freshness: stale perception is refused before planning
- delivery goal: only a fresh PERCEIVED person in memory; authored layout poses and stale sightings are refused
"""
import ast
import math
import time
from pathlib import Path

import numpy as np
import pytest

from crossbot.perception.types import Detection2D
from crossbot.perception.segmenter import FixtureSegmenter
from crossbot.robots.g1 import tray_perception as TP
from crossbot.robots.g1.tray import TraySpec
from crossbot.robots.g1.tray_skill import G1TraySkill, HeadFrame, TraySkillError

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ["crossbot/robots/g1/tray_skill.py", "crossbot/robots/g1/tray_perception.py", "crossbot/robots/g1/tray.py",
          "crossbot/robots/g1/wbc.py"]
FORBIDDEN_IMPORTS = ("isaacsim", "omni", "pxr", "carb")
SPEC = TraySpec()


@pytest.mark.parametrize("path", DEPLOY)
def test_deployment_modules_use_no_simulator_or_layout(path):
    src = (ROOT / path).read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for n in names:
                assert n.split(".")[0] not in FORBIDDEN_IMPORTS, f"{path} imports {n}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    assert "layout.yaml" not in arg.value and "coffee_lab_semantic" not in arg.value


def test_memory_goal_function_has_no_layout_input():
    src = (ROOT / "crossbot/robots/g1/carry_route.py").read_text()
    fn = src[src.index("def customer_goal_from_memory"):]
    tree = ast.parse(fn)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in ("open", "load_map")
    assert "load_map(" not in fn


def _render(T_cam_tray, K, h, w):
    """Z-buffer render of the tray surfaces into an aligned depth image (mm) + mask, camera optical frame."""
    lx, ly, ht, wt, bt = SPEC.depth_x, SPEC.length_y, SPEC.height, SPEC.wall, SPEC.bottom
    rng = np.random.default_rng(0)
    g = rng.uniform([-lx / 2, -ly / 2], [lx / 2, ly / 2], (400000, 2))
    inner = (np.abs(g[:, 0]) < lx / 2 - wt) & (np.abs(g[:, 1]) < ly / 2 - wt)
    P = np.c_[g, np.where(inner, bt, ht)]
    for cx, cy, r in [(0.08, 0.10, 0.05), (-0.08, 0.10, 0.05)]:          # cups hide floor patches
        P = P[(P[:, 0] - cx) ** 2 + (P[:, 1] - cy) ** 2 > r * r]
    Pc = P @ T_cam_tray[:3, :3].T + T_cam_tray[:3, 3]
    Pc = Pc[Pc[:, 2] > 0.05]
    u = np.round(K[0, 0] * Pc[:, 0] / Pc[:, 2] + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Pc[:, 1] / Pc[:, 2] + K[1, 2]).astype(int)
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    depth = np.full((h, w), np.inf)
    np.minimum.at(depth, (v[ok], u[ok]), Pc[ok, 2])
    mask = np.isfinite(depth)
    mm = np.where(mask, np.round(depth * 1000), 0).astype(np.uint16)
    return mm, mask


def _head_setup():
    # torso_link -> colour optical: camera 0.45 m above the torso origin, looking forward-down 55 deg
    a = math.radians(55)
    R_torso_cam = np.array([[0, -math.sin(a), math.cos(a)], [-1, 0, 0], [0, -math.cos(a), -math.sin(a)]])
    T = np.eye(4); T[:3, :3] = R_torso_cam; T[:3, 3] = [0.06, 0.0, 0.40]
    K = np.array([[380.0, 0, 320.0], [0, 380.0, 240.0], [0, 0, 1]])
    return T, K


def _tray_pose(dx=0.0, dy=0.0, yaw_deg=0.0):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    T = np.eye(4); T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; T[:3, 3] = [0.30 + dx, dy, -0.01]
    return T


@pytest.mark.parametrize("dx,dy,yaw", [(0.0, 0.0, 0.0), (0.02, -0.03, 6.0), (-0.03, 0.02, -8.0)])
def test_hal_frame_replay_tray_pose(dx, dy, yaw):
    T_to, K = _head_setup()
    T_tt = _tray_pose(dx, dy, yaw)
    mm, mask = _render(np.linalg.inv(T_to) @ T_tt, K, 480, 640)
    frame = {"rgb": np.zeros((480, 640, 3), np.uint8), "aligned_mm": mm, "depth_mm": mm}
    hf = HeadFrame.from_hal(frame, K, T_to, np.eye(3), stamp_s=time.time())
    ys, xs = np.nonzero(mask)
    seg = FixtureSegmenter({"*": [Detection2D("tray", 0.9, (xs.min(), ys.min(), xs.max(), ys.max()), mask)]})
    skill = G1TraySkill(ctrl=None)
    tp = skill.perceive_tray(hf, seg, with_cups=False)
    e = TP.pose_error(tp.T_torso_tray, T_tt)
    assert e["pos_m"] < 0.01 and abs(e["yaw_deg"]) < 1.5 and e["normal_deg"] < 1.5, e
    assert tp.tilt_deg < 1.5


def test_no_tray_detection_refuses():
    T_to, K = _head_setup()
    frame = {"rgb": np.zeros((480, 640, 3), np.uint8), "aligned_mm": np.zeros((480, 640), np.uint16)}
    hf = HeadFrame.from_hal(frame, K, T_to, np.eye(3), stamp_s=time.time())
    with pytest.raises(TraySkillError):
        G1TraySkill(ctrl=None).perceive_tray(hf, FixtureSegmenter({}), with_cups=False)


def test_stale_perception_refused_before_planning():
    skill = G1TraySkill(ctrl=None, max_age_s=1.0)
    est = TP.TrayEstimate(_tray_pose(), 1000, 800, 0.001, (0.33, 0.45))
    tp = __import__("crossbot.robots.g1.tray_skill", fromlist=["TrayPerception"]).TrayPerception(
        _tray_pose(), np.eye(6) * 1e-5, stamp_s=100.0, score=0.9, estimate=est)
    with pytest.raises(TraySkillError):
        skill.plan_grasp(tp, now=102.0)


def _person_graph(stamp):
    from crossbot.memory.graph import MemoryGraph
    from crossbot.memory.spatial import ObjectObservation
    g = MemoryGraph()
    g.ingest_observation(ObjectObservation("go2", "front_d435i", stamp, "map", [4.0, 2.0, 0.9], "person", 0.9,
                                           position_std=0.05), entity_type="person")
    return g


def test_delivery_goal_from_fresh_perceived_customer():
    from crossbot.robots.g1.carry_route import customer_goal_from_memory
    now = time.time()
    r = customer_goal_from_memory(_person_graph(now - 2.0), now, robot_xy=[0.0, 2.0], standoff=0.8)
    assert np.allclose(r["goal_xy"], [3.2, 2.0], atol=1e-6) and abs(r["goal_yaw"]) < 1e-6
    assert 1.9 < r["age_s"] < 2.5


def test_delivery_goal_refuses_stale_and_layout():
    from crossbot.memory.graph import MemoryGraph
    from crossbot.robots.g1.carry_route import CustomerNotFresh, customer_goal_from_memory
    now = time.time()
    with pytest.raises(CustomerNotFresh):
        customer_goal_from_memory(_person_graph(now - 60.0), now, robot_xy=[0.0, 2.0], max_age_s=10.0)
    g = MemoryGraph()
    g.add_entity("customer_layout", "person", "customer")
    g.set_layout_pose("customer_layout", [4.0, 2.0, 0.9], t=now)
    with pytest.raises(CustomerNotFresh):
        customer_goal_from_memory(g, now, robot_xy=[0.0, 2.0])


def test_truncated_tray_axis_refused_before_planning():
    skill = G1TraySkill(ctrl=None, max_age_s=10.0)
    est = TP.TrayEstimate(_tray_pose(), 1000, 800, 0.001, (0.27, 0.45), {"x": True, "y": False})
    tp = __import__("crossbot.robots.g1.tray_skill", fromlist=["TrayPerception"]).TrayPerception(
        _tray_pose(), np.eye(6) * 1e-5, stamp_s=100.0, score=0.9, estimate=est)
    with pytest.raises(TraySkillError, match="unobservable"):
        skill.plan_grasp(tp, now=100.5)
