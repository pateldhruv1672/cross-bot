"""run_lid_close (tools/datagen/collect.py) with a fake world: after the force-limited close, every motion must hold the
force-limited gripper target and never re-command a full close (lid_v12 ejected the lid that way). The function source is
taken from collect.py itself (AST), so this tests the real code path, not a copy. No Isaac, no cuRobo."""
import ast, json, math, types
from pathlib import Path
import numpy as np
from crossbot.datagen import lid as LIDM, world as W, success, objects as O

SRC = (Path(__file__).resolve().parents[1] / "tools/datagen/collect.py").read_text()
NEED_FN = {"run_lid_close", "lid_relation", "_seated", "_lid_now", "held_follow", "support_under", "place_contact", "_other_held", "lid_grasp_order"}
CLOSED, OPEN = 0.85, 0.0


def _load(ns):
    tree = ast.parse(SRC); body = []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in NEED_FN:
            body.append(n)
        elif isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) and t.id.startswith("LID_") for t in n.targets):
            body.append(n)
    exec(compile(ast.Module(body=body, type_ignores=[]), "collect.py", "exec"), ns)
    return ns


class FakeEp:
    def __init__(self, sc):
        self.sc = sc; self.obj_path = "/World/Task/cup"; self.lid_path = "/World/Task/lid"; self.lid = sc["objects"][1]
        self.tgt = {"left": (np.zeros(7), OPEN), "right": (np.zeros(7), OPEN)}
        self.tcp = {"left": np.array([-0.3, 0.2, 1.2]), "right": np.array([0.3, 0.2, 1.2])}
        self.lid_frame = np.array([0.15, 0.0, 0.9 - 0.0933]); self.cup = np.array([0.0, 0.1, 0.9])
        self.held = False; self.motion_grips = []; self.phase = None; self.lid_state = None; self.serving = None; self.k = 0
        self.dts = []; ep = self; self.holding = {"left": None, "right": None}
        class _Ctl:                                     # measured gripper drive = contact angle (0.087 rad)
            grip_idx = [7]
            def q(self_inner):
                v = np.zeros(8); v[7] = 0.087 if ep.held else 0.0; return v
        self.ctl = {"left": _Ctl(), "right": _Ctl()}
    def q(self, s): return np.zeros(7)
    def step(self, n=1): self.k += n
    def follow(self, side, traj, grip):
        self.tgt[side] = (np.zeros(7), grip); self.motion_grips.append((self.phase, grip)); self.dts.append((self.phase, traj.get("dt")))
        d = np.asarray(traj["_pos"]) - self.tcp[side]; self.tcp[side] = np.asarray(traj["_pos"], float)
        if self.held:
            if grip > 0.087 + LIDM.hold_lead_bound(LIDM.TAPER_DEG["dome"]) + 1e-9:   # beyond the safe hold (e.g. full re-close, lid_v12) ejects
                self.held = False; self.lid_frame = self.lid_frame + np.array([0.3, 0.0, 0.0])
            else:
                self.lid_frame = self.lid_frame + d
    def grip(self, side, to, secs, squeeze=0.06, rate=0.9):
        if to > self.tgt[side][1]:              # force-limited close stops at flange contact (0.087 rad) + lead
            g = 0.087 + squeeze; self.tgt[side] = (np.zeros(7), g); self.held = True; self.hold = g
        else:
            self.tgt[side] = (np.zeros(7), to)
            if self.held:                       # release: lid drops onto the bead if it is over the cup
                self.held = False
                if np.linalg.norm(self.lid_frame[:2] - self.cup[:2]) < 0.0015 and 0 <= self.lid_frame[2] - self.cup[2] <= 0.002:
                    self.lid_frame = self.cup.copy()


def _world(ep):
    pl = types.SimpleNamespace()
    pl.spheres = lambda side, q: []
    want = {}
    def plan_grasp(side, q_start, grasps, **kw):
        want["p"] = np.asarray(grasps[0]["pos"], float)
        return {"success": True, "goal_index": 0, "approach": {"q": [list(want["p"] + [0, 0, 0.06]) + [0] * 4], "_pos": want["p"] + [0, 0, 0.06]},
                "grasp": {"q": [list(want["p"]) + [0] * 4], "_pos": want["p"]}}
    pl.plan_grasp = plan_grasp
    pl.fk = lambda side, q: {"pos": list(q[:3]), "quat": [1.0, 0.0, 0.0, 0.0]}
    def line(goal_pos, side="right", n=30, dt=1 / 60):     # straight line from the current TCP, 0.5 s
        a = ep.tcp[side].copy(); b = np.asarray(goal_pos, float)
        return {"_pos": list(b), "dt": dt, "q": [list(a + (b - a) * k / (n - 1)) + [0.0] * 4 for k in range(n)]}
    pl.plan_waypoints = lambda side, q_start, waypoints, **kw: {"success": True, "traj": line(waypoints[0]["pos"], side)}
    pl.plan_pose = lambda side, q_start, goal, **kw: {"success": True, "traj": line(goal["pos"], side), "attach_info": {"slots": 16}}
    T = types.SimpleNamespace()
    def body_pose(path):
        if path == ep.lid_path:
            return {"pos": list(ep.lid_frame), "quat": [1, 0, 0, 0]}
        return {"pos": list(ep.cup), "quat": [1, 0, 0, 0]}
    T.body_pose = body_pose
    C = types.SimpleNamespace(GRIPPER_CLOSED=CLOSED, GRIPPER_OPEN=OPEN)
    def _tcp(e, side):
        if e.held and side == "right" and not hasattr(e, "_off"):
            e._off = e.tcp["right"] - e.lid_frame
        return e.tcp[side].copy(), [1, 0, 0, 0]
    ns = {"np": np, "math": math, "json": json, "pl": pl, "T": T, "C": C, "W": W, "LIDM": LIDM, "success": success, "geo": {"arm_bases": {"left": [-0.45, 0.387], "right": [0.45, 0.387]}},
          "PHYS_HZ": 120, "HS": __import__("crossbot.datagen.held_spheres", fromlist=["lid_spheres"]), "_tcp": _tcp, "_obj_now": lambda e, o: dict(o, pos=list(e.cup)), "_yaw_of": lambda q: 0.0}
    W_static = W.static_obstacles
    ns["W"] = types.SimpleNamespace(**{k: getattr(W, k) for k in dir(W) if not k.startswith("__")})
    ns["W"].static_obstacles = lambda g: []; ns["W"].fixture_obstacles = lambda sc: []
    return _load(ns)


def _scene():
    rng = np.random.default_rng(0)
    cup = O.sample_instance(rng, "d00864_cup", "cup").to_dict(); cup["pos"] = [0.0, 0.1, 0.9]; cup["role"] = "target"
    lid = O.sample_instance(rng, "d00864_lid", "lid").to_dict(); lid["pos"] = [0.15, 0.0, 0.9]; lid["role"] = "lid"
    return {"objects": [cup, lid], "goal": {"arm": "right"}}


def test_g_hold_after_close_never_full_close_and_lid_verified():
    sc = _scene(); ep = FakeEp(sc); ns = _world(ep)
    # pre-grasp tracking: TCP lands exactly (fake) -> correction offset 0, insert check must pass
    out = ns["run_lid_close"](ep, sc["objects"][0], "right")
    after_close = [g for (ph, g) in ep.motion_grips if ph in ("lid_lift", "lid_carry", "lid_align_descend", "lid_seat")]
    assert after_close, ep.motion_grips
    g_hold = 0.087 + LIDM.LID_HOLD_LEAD
    assert all(abs(g - g_hold) < 1e-12 for g in after_close), after_close
    assert all(g < CLOSED for g in after_close)
    assert out["ok"], out.get("failure")
    assert ep.lid_state == "verified_closed" and ep.serving["lid_verified_after_release"] is True
    assert abs(out["g_hold"] - (0.087 + LIDM.LID_HOLD_LEAD) / CLOSED) < 1e-3        # measured contact + bounded lead
    carry = [dt for (ph, dt) in ep.dts if ph == "lid_carry"]
    assert carry and carry[0] > 1 / 60 and out["time_scaling"] and all(t["v_scaled"] <= LIDM.CARRY_LIMITS["v_max"] + 1e-9 for t in out["time_scaling"])


def test_full_close_during_motion_would_be_caught():
    """Mutation check: if the carry re-commanded a full close, the fake world ejects the lid and the stage must fail."""
    sc = _scene(); ep = FakeEp(sc); ns = _world(ep)
    src = ns["run_lid_close"]
    import inspect
    code = ast.parse(ast.get_source_segment(SRC, next(n for n in ast.parse(SRC).body if isinstance(n, ast.FunctionDef) and n.name == "run_lid_close")))
    base = ast.unparse(code)
    for name in ("rl", "r2"):                     # lift and carry, one mutation at a time
        txt = base.replace(f"held_follow(ep, side, {name}['traj'], g_hold, out['time_scaling'])", f"ep.follow(side, {name}['traj'], C.GRIPPER_CLOSED)")
        assert txt != base, name
        ep = FakeEp(sc); ns = _world(ep); exec(compile(txt, "mut", "exec"), ns)
        out = ns["run_lid_close"](ep, sc["objects"][0], "right")
        assert not out["ok"] and ep.serving is None or not ep.serving["lid_verified_after_release"], (name, out.get("failure"))
    return
    exec(compile(txt, "mut", "exec"), ns)
    out = ns["run_lid_close"](ep, sc["objects"][0], "right")
    assert not out["ok"]
