"""Held-cup profile spheres, upright helpers, carry_plan fallback (collect.py by AST) and the service's path check."""
import ast, math, types
from pathlib import Path
import numpy as np
import pytest
from crossbot.datagen import held_spheres as H
from crossbot.datagen.objects import asset_config

CFG = asset_config("D00864")
ROOT = Path(__file__).resolve().parents[1]


def test_profile_spheres_fit_slots_cover_surface_and_overshoot_little():
    S = H.cup_spheres(CFG); m = H.cover_metrics(CFG, S)
    assert m["n"] <= 16
    assert m["uncovered_max_m"] <= H.UNCOVERED_BUDGET_M                  # covered by the 5 mm world padding
    assert m["over_top_m"] <= 0.0065 and m["over_bottom_m"] <= 0.013 and m["over_radial_m"] <= 0.005


def test_generic_big_sphere_would_violate_the_top_budget():
    # a single sphere enclosing the cup (what a coarse fit approaches) overshoots the brim by far more than the slot allows
    c = CFG["cup"]; R = math.hypot(c["top_d"] / 2, c["h"] / 2)
    m = H.cover_metrics(CFG, np.array([[*CFG["interior"]["axis_xy_m"], c["h"] / 2, R]]))
    assert m["uncovered_max_m"] == 0.0 and m["over_top_m"] > 0.01


def test_spheres_world_rotates_with_the_cup():
    S = H.cup_spheres(CFG); q90 = [math.cos(math.pi / 4), math.sin(math.pi / 4), 0, 0]      # 90 deg about x
    W = np.array(H.spheres_world(S, [1.0, 2.0, 3.0], q90))
    top = S[np.argmax(S[:, 2])]; wt = W[np.argmax(S[:, 2])]
    assert np.allclose(wt[:3], [1.0 + top[0], 2.0 - top[2], 3.0 + top[1]], atol=1e-9) and wt[3] == top[3]


def test_upright_axis_and_tilt():
    tool = [math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0]          # tool pitched 90 deg (side grasp)
    ax = H.up_axis_in_tool(tool, [1, 0, 0, 0])
    assert abs(H.tilt_deg_from_tool(tool, ax)) < 1e-9
    tilted = [math.cos(math.radians(10)), math.sin(math.radians(10)), 0, 0]   # extra 20 deg roll about world x
    qt = list(np.array([[tilted[0] * tool[0] - tilted[1] * tool[1] - tilted[2] * tool[2] - tilted[3] * tool[3]]]).ravel())
    R = H.quat_to_R(tilted) @ H.quat_to_R(tool); v = R @ np.array(ax)
    assert abs(math.degrees(math.acos(v[2])) - 20.0) < 1e-6


def test_tilt_guard():
    g = H.TiltGuard(20.0); q30 = [math.cos(math.radians(15)), math.sin(math.radians(15)), 0, 0]
    g.check(q30)                                             # inactive: nothing
    g.active = True; g.check([1, 0, 0, 0])
    with pytest.raises(H.TiltAbort):
        g.check(q30, "carry")
    assert 29.9 < g.max_seen < 30.1


def _load(names, ns):
    tree = ast.parse((ROOT / "tools/datagen/collect.py").read_text())
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=body, type_ignores=[]), "collect.py", "exec"), ns); return ns


class FakePl:
    def __init__(self, free_ok=True, free_tilt=179.0):
        self.calls = []; self.free_ok = free_ok; self.free_tilt = free_tilt
    def plan_pose(self, **kw):
        self.calls.append(("pose", kw))
        if not self.free_ok:
            return {"success": False, "status": "IK_FAIL"}
        if self.free_tilt > kw["upright"]["max_tilt_deg"]:
            return {"success": False, "status": f"upright_violation max_tilt {self.free_tilt:.1f} deg"}
        return {"success": True, "traj": {"q": [[0] * 7]}, "max_tilt_deg": self.free_tilt}
    def fk(self, side, q):
        return {"pos": [0.0, 0.0, 1.0], "quat": [1, 0, 0, 0]}
    def plan_waypoints(self, **kw):
        self.calls.append(("wp", kw)); return {"success": True, "traj": {"q": [[0] * 7]}, "max_tilt_deg": 3.0}


def test_carry_plan_falls_back_to_cartesian_only_on_upright_violation():
    up = {"axis_tool": [0, 0, 1], "max_tilt_deg": 15.0}; goal = {"pos": [0.3, 0.1, 1.05], "quat": [1, 0, 0, 0]}
    pl = FakePl(free_tilt=179.0); ns = _load({"carry_plan", "cartesian_chains"}, {"pl": pl, "np": np})
    r = ns["carry_plan"]("left", [0] * 7, goal, [], [], {"box": {}}, up)
    assert r["success"] and r["upright_fallback"] and [c[0] for c in pl.calls] == ["pose", "wp"]
    wps = pl.calls[1][1]["waypoints"]
    assert len(wps) == 1 and wps[0]["pos"] == goal["pos"]                          # direct straight segment first
    chains = ns["cartesian_chains"](np.array([0.0, 0.0, 1.0]), goal)
    assert [c[0]["pos"][2] for c in chains[1:]] == [pytest.approx(1.07), pytest.approx(1.10)] and all(c[-1]["pos"] == goal["pos"] for c in chains)
    assert all(w["quat"] == goal["quat"] for w in wps) and pl.calls[1][1]["upright"] == up and pl.calls[1][1]["attach"] == {"box": {}}
    pl2 = FakePl(free_tilt=5.0); ns2 = _load({"carry_plan", "cartesian_chains"}, {"pl": pl2, "np": np})
    assert ns2["carry_plan"]("left", [0] * 7, goal, [], [], {}, up)["success"] and len(pl2.calls) == 1
    pl3 = FakePl(free_ok=False); ns3 = _load({"carry_plan", "cartesian_chains"}, {"pl": pl3, "np": np})
    assert not ns3["carry_plan"]("left", [0] * 7, goal, [], [], {}, up)["success"] and len(pl3.calls) == 1   # other failures: no fallback


def test_service_upright_check_refuses_tilted_paths():
    tree = ast.parse((ROOT / "crossbot/datagen/curobo_service.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PlannerService")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_upright")
    ns = {}; exec(compile(ast.Module(body=[fn], type_ignores=[]), "svc", "exec"), ns)
    angles = np.radians(np.linspace(0, 40, 11))
    svc = types.SimpleNamespace(fk=lambda side, q: {"pos": [0, 0, 0], "quat": [math.cos(q[0] / 2), math.sin(q[0] / 2), 0, 0]})
    out = {"success": True, "traj": {"q": [[a] + [0] * 6 for a in angles]}}
    ns["_upright"](svc, "left", out, {"axis_tool": [0, 0, 1], "max_tilt_deg": 15.0})
    assert not out["success"] and "upright_violation" in out["status"] and abs(out["max_tilt_deg"] - 40.0) < 1e-6 and "traj" not in out
    out2 = {"success": True, "traj": {"q": [[a] + [0] * 6 for a in angles / 4]}}
    ns["_upright"](svc, "left", out2, {"axis_tool": [0, 0, 1], "max_tilt_deg": 15.0})
    assert out2["success"] and abs(out2["max_tilt_deg"] - 10.0) < 1e-6
