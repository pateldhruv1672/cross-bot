"""Stub-planner regression tests for the planner service's held-segment guards (review 8b3ec64 F3): each test pins one
behaviour whose removal survived the whole suite (M4 fingers off with attach, M5 support empties the world, M6 gripper
vs support unchecked, M8 coarse densification, M9 other arm's held object ignored, M15 held vs other arm dropped, M16
coarse tilt sampling) plus the F1 contact rules. No GPU: cuRobo is replaced by recording stubs."""
import ast, math, types
from pathlib import Path
import numpy as np
import pytest
import crossbot.datagen.curobo_service as CS

ROOT = Path(__file__).resolve().parents[1]
FINGERS = ["left_outer_knuckle", "left_finger", "left_inner_knuckle", "right_outer_knuckle", "right_finger", "right_inner_knuckle", "attached_object"]
YAW90 = [math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)]
TRAY = {"name": "machine_drip_tray", "dims": [0.191, 0.0755, 0.0284], "pos": [-0.6346, -0.0574, 0.9287], "quat": YAW90}   # top 0.9429
WAND = {"name": "machine_steam_wand", "dims": [0.0805, 0.0087, 0.1714], "pos": [-0.6507, 0.0535, 1.06], "quat": YAW90}
CUP = {"name": "cup", "dims": [0.0802, 0.0802, 0.1052], "pos": [0.0, 0.1, 0.9 + 0.0501]}       # W.object_box of the cup: top 1.0027
TOP = 0.9429


class FakeMP:
    def __init__(self):
        self.disabled = []; self.enabled = []; self.worlds = []
        self.kinematics = types.SimpleNamespace(config=types.SimpleNamespace(kinematics_config=types.SimpleNamespace(grasp_contact_link_names=list(FINGERS))))
        self.attachment_manager = types.SimpleNamespace(detach=lambda: None)
    def disable_link_collision(self, links): self.disabled.append(list(links))
    def enable_link_collision(self, links): self.enabled.append(list(links))
    def plan_pose_waypoints(self, *a, **k): return None
    def update_world(self, scene): self.worlds.append(scene)


def make_svc(monkeypatch=None):
    s = CS.PlannerService.__new__(CS.PlannerService)
    s.mp = FakeMP(); s._attached = False; s.base = {"left": np.eye(4), "right": np.eye(4)}; s.base_inv = {"left": np.eye(4), "right": np.eye(4)}
    s._js = lambda q: q; s._goal_waypoints = lambda side, w: w; s._planning_frame_pose = lambda: None
    s._attached_world = lambda side, q: np.array([[0.0, 0.0, 1.2, 0.01]])
    s._scene = lambda side, obs, other: {"obstacles": [dict(o) for o in obs], "other": [list(x) for x in (other or [])]}
    if monkeypatch is not None:
        monkeypatch.setattr(CS, "attach_explicit", lambda *a, **k: {"model": "explicit"})
        monkeypatch.setattr(CS, "attach_capped", lambda *a, **k: {"model": "capped"})
    return s


def place_attach(ref_z=TOP + 0.004, xy=(-0.62, -0.061), names=("machine_drip_tray",)):
    return {"box": {"name": "carried", "dims": [0.08, 0.08, 0.1], "pos": [xy[0], xy[1], ref_z + 0.05]}, "spheres": [[xy[0], xy[1], ref_z + 0.05, 0.03]],
            "support": list(names), "contact": {"kind": "place", "ref": [xy[0], xy[1], ref_z], "ref_min_z": TOP - 0.0005, "band_top_z": TOP + 0.015,
                                                "lateral": {"footprint_margin": 0.010}}}


# ---- M4: fingers must not be disabled while an object is held -------------------------------------------------------
def test_fingers_stay_enabled_with_a_held_object():
    s = make_svc(); s._prep = lambda *a, **k: None
    s.plan_waypoints("left", [0] * 7, [{"pos": [0, 0, 1], "quat": [1, 0, 0, 0]}], [], attach={"box": {"name": "carried"}})
    assert s.mp.disabled == []                                      # nothing disabled with attach (default disable_contact=True)
    s2 = make_svc(); s2._prep = lambda *a, **k: None
    s2.plan_waypoints("left", [0] * 7, [{"pos": [0, 0, 1], "quat": [1, 0, 0, 0]}], [])          # insertion without object: fingers relieved
    assert s2.mp.disabled and "left_finger" in s2.mp.disabled[0]
    s3 = make_svc(); s3._prep = lambda *a, **k: None
    s3.plan_waypoints("left", [0] * 7, [{"pos": [0, 0, 1], "quat": [1, 0, 0, 0]}], [], disable_contact=False, check_gripper=True)
    assert s3.mp.disabled == []


# ---- M5 / F1: support stays in the world (trimmed), only whitelisted supports with a contact spec ---------------------
def test_support_is_trimmed_never_removed(monkeypatch):
    s = make_svc(monkeypatch); other = [[0.3, 0.3, 1.1, 0.02]]; oh = [[0.4, 0.3, 1.1, 0.03]]
    s._prep("left", [TRAY, WAND, CUP], other, place_attach(), [0] * 7, other_held=oh)
    world = s.mp.worlds[-1]["obstacles"]; by = {o["name"]: o for o in world}
    assert {"machine_drip_tray", "machine_steam_wand", "cup", "carried"} <= set(by)
    t = by["machine_drip_tray"]; top = t["pos"][2] + t["dims"][2] / 2
    assert abs(top - (TOP - CS.SUPPORT_TRIM_M["place"])) < 1e-9 and t["pos"][:2] == TRAY["pos"][:2] and t["dims"][:2] == TRAY["dims"][:2]
    assert abs(t["pos"][2] - t["dims"][2] / 2 - (TRAY["pos"][2] - TRAY["dims"][2] / 2)) < 1e-12      # bottom unchanged
    assert by["machine_steam_wand"] == WAND                                                         # non-support untouched
    # M9: the other arm's held object reaches cuRobo's world and the gate
    assert oh[0] in s.mp.worlds[-1]["other"] and other[0] in s.mp.worlds[-1]["other"]
    assert oh[0] in s._gate_ctx["other"] and s._gate_ctx["contact"]["kind"] == "place"


@pytest.mark.parametrize("attach,why", [
    (dict(place_attach(names=("machine_steam_wand",))), "whitelisted"),                               # wand as support
    ({k: v for k, v in place_attach().items() if k != "contact"}, "contact spec"),                      # no band / containment
    (dict(place_attach(), contact=dict(place_attach()["contact"], ref_min_z=TOP - 0.010)), "penetration"),   # 10 mm into the tray allowed
    (dict(place_attach(), contact=dict(place_attach()["contact"], kind="lid_seat")), "whitelisted"),     # tray is not a lid seat
    (dict(place_attach(), contact={k: v for k, v in place_attach()["contact"].items() if k != "lateral"}), "footprint"),
])
def test_invalid_supports_are_refused(monkeypatch, attach, why):
    s = make_svc(monkeypatch)
    with pytest.raises(CS.SupportError, match=why):
        CS.validate_contact(attach, [TRAY, WAND, CUP])
    out = s.plan_waypoints("left", [0] * 7, [{"pos": [0, 0, 1], "quat": [1, 0, 0, 0]}], [TRAY, WAND, CUP], attach=attach)
    assert out["success"] is False and "invalid_support" in out["status"] and not s.mp.worlds      # refused before touching the world


# ---- gate stubs ------------------------------------------------------------------------------------------------------
def gate_svc(monkeypatch, obstacles, attach, G, H, other=(), other_held=()):
    s = make_svc(monkeypatch)
    s._prep("left", obstacles, list(other), attach, [0] * 7, other_held=list(other_held))
    n = len(G); Ts = []
    for k in range(n):
        T = np.eye(4); T[:3, 3] = (H[k, 0, :3] - H[0, 0, :3]) if np.asarray(H).size else 0.0; Ts.append(T)
    s._path_samples = lambda side, q, q0: (Ts, np.asarray(G, float), np.asarray(H, float))
    s._held_S0 = np.asarray(H[0]) if np.asarray(H).size else np.zeros((0, 4))
    out = {"success": True, "traj": {"q": [[0] * 7] * n}}
    s._held_gate("left", out, attach, obstacles, [0] * 7)
    return out


def line(p0, p1, r, n=60):
    return np.array([[[*(np.asarray(p0) + (np.asarray(p1) - np.asarray(p0)) * k / (n - 1)), r]] for k in range(n)])


FAR_G = np.array([[[0.5, 0.5, 1.5, 0.01]]] * 60)


def held_line(z0, z1, xy=(-0.62, -0.061), r=0.01, n=60):
    # sphere centre = ref + r (sphere bottom at the reference point)
    return line([xy[0], xy[1], z0 + r], [xy[0], xy[1], z1 + r], r, n)


def test_place_contact_positive_control(monkeypatch):
    a = place_attach(ref_z=TOP + 0.040)
    out = gate_svc(monkeypatch, [TRAY], a, FAR_G, held_line(TOP + 0.040, TOP + 0.004))
    assert out["success"] is True, out.get("status")
    assert out["gate"]["contact"]["overlap_samples"] > 0 and out["gate"]["contact"]["violations"] == 0


def test_cup_10mm_into_the_tray_is_refused(monkeypatch):
    a = place_attach(ref_z=TOP + 0.040)
    out = gate_svc(monkeypatch, [TRAY], a, FAR_G, held_line(TOP + 0.040, TOP - 0.010))
    assert out["success"] is False and "contact_violation" in out["status"] and "below the allowed contact depth" in out["status"]


def test_contact_outside_the_footprint_is_refused(monkeypatch):
    xy = (-0.6346 + 0.0755 / 2 - 0.004, -0.0574)              # tray yawed 90 deg: 4 mm inside its world-x edge, outside footprint - 10 mm
    a = place_attach(ref_z=TOP + 0.040, xy=xy)
    out = gate_svc(monkeypatch, [TRAY], a, FAR_G, held_line(TOP + 0.040, TOP + 0.004, xy=xy))
    assert out["success"] is False and "lateral containment" in out["status"]


def lid_attach(ref_z, cxy=(0.0, 0.1), seat=0.9 + 0.0933):
    return {"box": {"name": "carried", "dims": [0.086, 0.086, 0.023], "pos": [cxy[0], cxy[1], ref_z + 0.01]}, "spheres": [[cxy[0], cxy[1], ref_z + 0.01, 0.01]],
            "support": ["cup"], "contact": {"kind": "lid_seat", "ref": [cxy[0], cxy[1], ref_z], "ref_min_z": seat - 0.001, "band_top_z": seat - 0.001 + 0.021,
                                            "lateral": {"center": [0.0, 0.1], "tol": 0.0015}}}


def test_lid_seat_positive_and_off_centre_negative(monkeypatch):
    seat = 0.9 + 0.0933
    ok = gate_svc(monkeypatch, [CUP], lid_attach(seat + 0.022), FAR_G, line([0.0, 0.1, seat + 0.032], [0.0, 0.1, seat + 0.011], 0.01))
    assert ok["success"] is True and ok["gate"]["contact"]["overlap_samples"] > 0, ok.get("status")
    off = (0.015, 0.1)                                              # 15 mm off-centre
    bad = gate_svc(monkeypatch, [CUP], lid_attach(seat + 0.022, cxy=off), FAR_G, line([off[0], off[1], seat + 0.032], [off[0], off[1], seat + 0.011], 0.01))
    assert bad["success"] is False and "lateral containment" in bad["status"]
    deep = gate_svc(monkeypatch, [CUP], lid_attach(seat + 0.022), FAR_G, line([0.0, 0.1, seat + 0.032], [0.0, 0.1, seat + 0.006], 0.01))
    assert deep["success"] is False and "below the allowed contact depth" in deep["status"]


# ---- M6: gripper vs the support (unpadded) ---------------------------------------------------------------------------
def test_gripper_inside_the_support_is_refused(monkeypatch):
    a = place_attach(ref_z=TOP + 0.040)
    G = line([-0.60, -0.06, TOP + 0.03], [-0.60, -0.06, TOP - 0.003], 0.002)         # fingertip sphere 5 mm into the tray
    out = gate_svc(monkeypatch, [TRAY], a, G, held_line(TOP + 0.040, TOP + 0.004))
    assert out["success"] is False and out["status"].startswith("gripper_clearance_violation") and "support, unpadded" in out["status"]


# ---- M15 / M9: held object vs the other arm and the other arm's held object --------------------------------------------
def test_held_object_vs_other_arm_and_its_held_object(monkeypatch):
    H = line([0.0, 0.0, 1.30], [0.0, 0.0, 1.20], 0.02)
    for kw in ({"other": [[0.0, 0.0, 1.22, 0.02]]}, {"other_held": [[0.0, 0.0, 1.22, 0.02]]}):
        out = gate_svc(monkeypatch, [], {"box": {"name": "carried"}, "spheres": [[0, 0, 1.3, 0.02]]}, FAR_G, H, **kw)
        assert out["success"] is False and out["status"].startswith("held_clearance_violation"), kw
    clear = gate_svc(monkeypatch, [], {"box": {"name": "carried"}, "spheres": [[0, 0, 1.3, 0.02]]}, FAR_G, H, other=[[0.3, 0.3, 1.2, 0.02]])
    assert clear["success"] is True


# ---- M8: densification -----------------------------------------------------------------------------------------------
def test_densification_bounds_the_step():
    assert CS.GATE_STEP_M <= 0.001
    ev = lambda Q: (np.asarray(Q)[:, None, :3] * np.array([0.05, 0.0, 0.0]), None)       # 50 mm per unit joint motion
    Q, _ = CS.densify_path(np.array([[0.0] * 7, [1.0] + [0.0] * 6]), ev)
    pts = np.asarray(Q)[:, :3] * np.array([0.05, 0.0, 0.0])
    assert len(Q) >= 50 and np.abs(np.diff(pts[:, 0])).max() <= CS.GATE_STEP_M + 1e-12
    src = (ROOT / "crossbot/datagen/curobo_service.py").read_text(); fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "_path_samples")
    assert "densify_path(" in ast.unparse(fn) and "step=" not in ast.unparse(fn).split("densify_path(")[1].split(")")[0]


def test_gate_certifies_with_the_actual_step(monkeypatch):
    # a sample-to-sample jump of 20 mm next to a wall: min clearance positive but certified negative -> refused
    wall = {"name": "wall", "pos": [0.0, 0.0, 1.0], "dims": [0.01, 1.0, 1.0]}
    H = np.array([[[0.0295, 0, 1.0, 0.01]], [[0.0495, 0, 1.0, 0.01]]])         # min clearance 9.5 mm, step 20 mm -> certified -0.5 mm
    out = gate_svc(monkeypatch, [wall], {"box": {"name": "carried"}, "spheres": H[0].tolist()}, np.array([[[0.5, 0.5, 1.5, 0.01]]] * 2), H)
    assert out["gate"]["held"]["min_mm"] > 0 and out["success"] is False


# ---- M16: tilt checked on every sample -------------------------------------------------------------------------------
def test_upright_checks_every_sample():
    s = make_svc(); tilt = {3: 40.0}
    def fk(side, q):
        a = math.radians(tilt.get(int(q[0]), 0.0)); return {"pos": [0, 0, 1], "quat": [math.cos(a / 2), math.sin(a / 2), 0, 0]}
    s.fk = fk
    out = {"success": True, "traj": {"q": [[k] + [0] * 6 for k in range(10)]}}
    s._upright("left", out, {"axis_tool": [0, 0, 1], "max_tilt_deg": 15.0})
    assert out["success"] is False and "upright_violation" in out["status"]
