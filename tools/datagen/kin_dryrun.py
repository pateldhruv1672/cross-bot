"""Kinematic dry run of the collector's cup skills (no Isaac): executes the REAL tools/datagen/collect.py skill code
(AST-extracted functions and constants) against an in-process cuRobo PlannerService and a kinematic world:
follow() jumps to the trajectory end and carries a held object rigidly with the TCP; grip() closes onto the nearest
object within 40 mm of the TCP; release() settles the object onto the support below it (lid: onto the cup rim if within
3 mm of its axis). Physics (contacts, slip, sag, drift, verification dynamics) is NOT simulated: a failure that
reproduces here is a planning/geometry failure; one that does not is physics- or state-dependent.

    PYTHONPATH=.:tools/envs python tools/datagen/kin_dryrun.py --cases /tmp/cases.json --out /tmp/dry.json [--repeats 3]
case = {"id", "variant", "machine_pose_local": {x, y, facing_deg}, "scene": <meta.scene>, "q": {"left": [7], "right": [7]} | null,
        "cup_pose": {pos, quat} | null, "lid_pose": {pos, quat} | null}
"""
import argparse, ast, json, math, sys, time, types, copy
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "tools/envs")]
from crossbot.datagen import world as W, held_spheres as HS, fill as FILL, lid as LIDM, success, config, multitable as MT, randomize
from crossbot.datagen.objects import asset_config
import crossbot.datagen.curobo_service as CS
import coffee_station as cs

HOME = [0.0, -0.6, 0.0, 1.0, 0.0, 1.6, 0.0]
DIAG = False
OVERRIDES = {}
RESPAWN = False
OPEN_TRAY = False
GRIP_OPEN, GRIP_CLOSED = 0.0, 0.85
SKIP_ASSIGN = {"a", "lo", "hi", "pl", "cfg", "_", "ap", "jobs", "OUT", "VARIANTS", "app", "tl", "stage", "S", "geo", "T", "arms", "rigs", "rig_nominal",
               "HELD_SLOTS", "HELD_LAYOUT", "ACFG", "summary", "MULTI", "QX", "ENV_OFFSET", "_MT_YIELD", "HOME"}


class InProc:
    """Planner client stand-in: same kwargs as crossbot.datagen.planner_client.Planner; logs every call."""
    def __init__(self, svc):
        self.svc = svc; self.log = []; self.ep = None

    def __getattr__(self, op):
        fn = getattr(self.svc, op)
        def call(**kw):
            t0 = time.time(); out = fn(**kw)
            if op.startswith("plan"):
                self.log.append({"op": op, "phase": getattr(self.ep, "phase", None), "side": kw.get("side"), "success": bool(out.get("success")),
                                 "status": str(out.get("status"))[:160], "s": round(time.time() - t0, 2), "gate": out.get("gate"),
                                 "attach": bool(kw.get("attach")), "n_grasps": len(kw.get("grasps") or []) or None})
            return out
        return call


def link_index(svc):
    import yaml
    kp = svc.mp.attachment_manager.kinematics_params
    names = list(yaml.safe_load(open(ROOT / "configs/curobo/xarm7_gripper_planning.yml"))["robot_cfg"]["kinematics"]["collision_link_names"])
    lab = {}
    for n in names:
        try:
            for i in kp.get_sphere_index_from_link_name(n).cpu().numpy().tolist():
                lab[int(i)] = n
        except Exception:
            pass
    return lab


def diag_start(svc, side, q_start, obstacles, attach=None, other=(), support=(), trim=None, contact_links=()):
    """Robot spheres (and the held model) at q_start vs the world cuRobo sees (padded boxes, trimmed supports, other-arm
    spheres): the deepest penetrations, labelled by link and obstacle. Disabled links (link_base, contact links when
    disabled) are reported separately."""
    t = svc.torch; X = t.zeros(1, svc.dof, device="cuda"); X[0, :7] = t.tensor(list(q_start)[:7], dtype=t.float32, device="cuda")
    st = svc.mp.compute_kinematics(svc.JointState.from_position(X, joint_names=svc.joint_names))
    sph = st.robot_spheres.reshape(-1, 4).cpu().numpy(); Tb = svc.base[side]
    P = sph[:, :3] @ Tb[:3, :3].T + Tb[:3, 3]; R = sph[:, 3]; lab = link_index(svc)
    world = []
    for b in obstacles:
        if b.get("name") in support and trim:
            b = CS.trimmed_support(b, trim)
        world.append(b)
    hits = []
    for i in range(len(P)):
        if R[i] <= 0 or lab.get(i, "?") in ("attached_object",):
            continue
        for b in world:
            d = CS.path_clearance(np.array([[[*P[i], R[i]]]]), [b])["min_m"]
            if d < 0:
                hits.append((round(d * 1000, 1), lab.get(i, "?"), b.get("name")))
        for s in other:
            d = float(np.linalg.norm(P[i] - np.asarray(s[:3]))) - R[i] - s[3]
            if d < 0:
                hits.append((round(d * 1000, 1), lab.get(i, "?"), "other_arm"))
    for s in (attach or {}).get("spheres") or []:
        for b in world:
            if b.get("name") in support:
                continue
            d = CS.path_clearance(np.array([[s]]), [b])["min_m"]
            if d < 0:
                hits.append((round(d * 1000, 1), "HELD", b.get("name")))
    hits.sort()
    agg = {}
    for d, l, o in hits:
        k = f"{l}|{o}"; agg[k] = min(agg.get(k, 0), d)
    return dict(sorted(agg.items(), key=lambda kv: kv[1])[:8])


class DiagProc(InProc):
    """InProc that, on a failed waypoint/pose plan, records start-state penetrations and whether the goal is reachable
    by a free-space plan_pose (straight-line structure vs unreachable goal)."""
    def __getattr__(self, op):
        base = InProc.__getattr__(self, op)
        if op not in ("plan_waypoints", "plan_pose", "plan_grasp"):
            return base
        def call(**kw):
            out = base(**kw)
            if not out.get("success") and "violation" not in str(out.get("status")) and "invalid_support" not in str(out.get("status")):
                d = {}
                try:
                    att = kw.get("attach"); sup = set((att or {}).get("support") or [])
                    trim = CS.SUPPORT_TRIM_M.get(((att or {}).get("contact") or {}).get("kind")) if sup else None
                    d["start_penetrations_mm"] = diag_start(self.svc, kw["side"], kw["q_start"], kw.get("obstacles") or [], att, list(kw.get("other_spheres") or []) + list(kw.get("other_held") or []), sup, trim)
                    if op == "plan_waypoints":
                        g = kw["waypoints"][-1]
                        rp = self.svc.plan_pose(side=kw["side"], q_start=kw["q_start"], goal=g, obstacles=kw.get("obstacles") or [], other_spheres=kw.get("other_spheres"),
                                                attach=att, other_held=kw.get("other_held"))
                        d["goal_free_space_plan"] = bool(rp.get("success")); d["goal_free_space_status"] = str(rp.get("status"))[:80]
                        if rp.get("success"):
                            f0 = self.svc.fk(kw["side"], kw["q_start"]); d["segment_len_mm"] = round(float(np.linalg.norm(np.asarray(g["pos"]) - np.asarray(f0["pos"]))) * 1000, 1)
                except Exception as e:
                    d["diag_error"] = repr(e)[:200]
                self.log[-1]["diag"] = d
            return out
        return call


def load_collector(ns):
    src = (ROOT / "tools/datagen/collect.py").read_text(); tree = ast.parse(src); body = []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name not in ("Episode", "_main", "episode_meta", "_make_ctl", "T_of"):
            body.append(n)
        elif isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) and t.id not in SKIP_ASSIGN for t in n.targets):
            try:
                exec(compile(ast.Module(body=[n], type_ignores=[]), "collect.py", "exec"), ns)
            except Exception:
                pass
    exec(compile(ast.Module(body=body, type_ignores=[]), "collect.py", "exec"), ns)
    return ns


def T4(pos, quat):
    return CS.T_from(pos, quat)


def pose_of(T):
    return {"pos": T[:3, 3].tolist(), "quat": CS.R_to_quat(T[:3, :3]).tolist()}


class FakeTask:
    def __init__(self, world):
        self.world = world; self.stage = None
    def body_pose(self, path):
        p = self.world[path.rsplit("/", 1)[-1]]; return {"pos": list(p["pos"]), "quat": list(p["quat"])}
    def button_travel(self):
        return {}
    def finger_prims(self, *a, **k):
        return []


class Ctl:
    def __init__(self, ep, side):
        self.ep, self.side = ep, side; self.arm_idx = np.arange(7); self.grip_idx = np.array([7])
    def q(self):
        return np.r_[self.ep.qs[self.side], self.ep.gq[self.side]]
    def tcp_pose(self):
        f = self.ep.pl.fk(side=self.side, q=list(self.ep.qs[self.side])); return np.asarray(f["pos"]), list(f["quat"]), None
    def apply(self, *a, **k):
        pass


class KinEp:
    def __init__(self, job, sc, world, pl, ns, cup_id, lid_id):
        self.job, self.sc, self.world, self.pl, self.ns = job, sc, world, pl, ns
        self.qs = {"left": np.array(HOME), "right": np.array(HOME)}; self.gq = {"left": 0.0, "right": 0.0}
        self.ctl = {s: Ctl(self, s) for s in ("left", "right")}; self.tgt = {s: (np.array(HOME), GRIP_OPEN) for s in ("left", "right")}
        self.k = 0; self.track = []; self.grip_closed = []; self.events = []; self.phase = "start"; self.held = {"left": None, "right": None}
        self.obj_path = f"/T/{cup_id}"; self.lid_path = f"/T/{lid_id}" if lid_id else None
        self.lid = next((o for o in sc["objects"] if o.get("role") == "lid"), None); self.lid_state = "staged" if self.lid else None
        self.acting = None; self.serving = None; self.chain_stage = None
        a0 = sc["objects"][0].get("asset") or {}; self.fill_fraction = a0.get("fillFraction"); self.fill_ml = a0.get("liquid_volume_ml")
        self.fill_source = None; self.fill_dynamic = False; self.brew_log = []; self.panel = types.SimpleNamespace(update=lambda *a: None, state=None)
        self.tilt_guard = HS.TiltGuard(); self.holding = {"left": None, "right": None}; self.time_scaling = []; self.accel = HS.AccelMonitor(0.5)
        self.w = None; self.max_tilt = 0.0

    def q(self, s):
        return self.qs[s].copy()

    def _fk(self, s, q):
        f = self.pl.fk(side=s, q=list(q)); return T4(f["pos"], f["quat"])

    def follow(self, side, traj, grip, *a, **k):
        q1 = np.asarray(traj["q"][-1], float)[:7]; name = self.held[side]
        if name:
            M = self._fk(side, q1) @ np.linalg.inv(self._fk(side, self.qs[side]))
            self.world[name] = pose_of(M @ T4(self.world[name]["pos"], self.world[name]["quat"]))
            if name == self.obj_path.rsplit("/", 1)[-1]:
                self.max_tilt = max(self.max_tilt, success.tilt_deg(self.world[name]["quat"]))
        self.qs[side] = q1; self.tgt[side] = (q1, grip); self.step(max(1, int(len(traj["q"]))))

    def grip(self, side, g, dur=0.6, **k):
        tcp = self._fk(side, self.qs[side])[:3, 3]
        if g > 0.4 and not self.held[side]:
            best = None
            for name, p in self.world.items():
                c = np.asarray(p["pos"], float) + (np.array([0, 0, 0.075]) if name == self.obj_path.rsplit("/", 1)[-1] else np.array([0, 0, 0.0933 + 0.010]))
                d = float(np.linalg.norm(c - tcp))
                if d < 0.045 and (best is None or d < best[0]):
                    best = (d, name)
            if best:
                self.held[side] = best[1]
            self.gq[side] = 0.39 if self.held[side] else g
        elif g <= 0.4 and self.held[side]:
            self._settle(self.held[side]); self.held[side] = None; self.gq[side] = g
        else:
            self.gq[side] = g
        self.tgt[side] = (self.qs[side], g); self.step(int(max(dur, 0.1) * 120))

    def _settle(self, name):
        p = np.asarray(self.world[name]["pos"], float); cup = self.obj_path.rsplit("/", 1)[-1]
        if self.lid_path and name == self.lid_path.rsplit("/", 1)[-1]:
            c = self.world[cup]; rim = HS.lid_base_point(c["pos"], c["quat"], 0.0933); base = HS.lid_base_point(p, self.world[name]["quat"], 0.0933)
            if np.linalg.norm(base[:2] - rim[:2]) <= 0.003 and -0.003 <= base[2] - rim[2] <= 0.030:
                self.world[name] = dict(c); return
        boxes = W.static_obstacles(self.ns["geo"]) + W.fixture_obstacles(self.sc)
        tops = [b["pos"][2] + b["dims"][2] / 2 for b in boxes if self.ns["support_under"]([b], p[:2], b["pos"][2] + b["dims"][2] / 2)]
        tops = [t for t in tops if t <= p[2] + 0.002]
        if tops and p[2] - max(tops) <= 0.015:
            p[2] = max(tops); self.world[name] = {"pos": p.tolist(), "quat": self.world[name]["quat"]}

    def step(self, n=1):
        for _ in range(int(n) // 8 + 1):
            self.k += 8; c = self.world[self.obj_path.rsplit("/", 1)[-1]]; self.track.append({"pos": list(c["pos"]), "quat": list(c["quat"])})
            self.grip_closed.append(any(self.held.values()))

    def record(self):
        pass


def run_case(case, svc, cfg, acfg, layout, repeats):
    mp = case["machine_pose_local"]; geo = MT.table_geometry(mp["x"], mp["y"], mp["facing_deg"]); geo["stand"] = cs.stand_pose(randomize.load_setup())
    sc = copy.deepcopy(case["scene"]); pl = (DiagProc if DIAG else InProc)(svc); results = []
    task = case.get("task", "cup_place")
    if OPEN_TRAY and case["variant"] == "handover_to_tray":
        # lid parked: same scene/seed without the lid -> open-cup tray placement variant (never pooled with lidded results)
        sc["objects"] = [o for o in sc["objects"] if o.get("role") != "lid"]; sc.pop("lid", None)
        case = dict(case, variant="handover_to_tray_open", lid_pose=None); task = "cup_place_open"
    if RESPAWN and case["variant"] == "spout_to_handover":
        # UNDER_SPOUT_SPAWN v2 (distribution change): same seed, cup moved to the reviewed in-slot target +-3 mm
        o = sc["objects"][0]; spout = np.asarray(geo["machine"]["features"]["cup_place"][:2], float)
        rng = np.random.default_rng(int(sc["job"].get("seed", 0)) + 31)
        p = randomize.under_spout_target(geo, spout) + rng.uniform(-randomize.UNDER_SPOUT_JITTER_M, randomize.UNDER_SPOUT_JITTER_M, 2)
        o["pos"] = [float(p[0]), float(p[1]), float(o["pos"][2])]; case = dict(case, cup_pose={"pos": list(o["pos"]), "quat": W.yaw_quat(o["yaw_deg"])})
    for rep in range(repeats):
        ns = {"np": np, "math": math, "json": json, "time": time, "traceback": __import__("traceback"), "W": W, "HS": HS, "FILL": FILL, "LIDM": LIDM, "success": success,
              "C": types.SimpleNamespace(GRIPPER_OPEN=GRIP_OPEN, GRIPPER_CLOSED=GRIP_CLOSED), "cfg": cfg, "geo": geo, "pl": pl, "ACFG": acfg,
              "HELD_LAYOUT": layout, "HELD_SLOTS": 32, "ENV_OFFSET": np.zeros(3), "a": types.SimpleNamespace(diagnostic="", lid_only=False, then_tray=False, fill=""),
              "MULTI": False, "HOME": np.array(HOME)}
        load_collector(ns)
        for k, v in (OVERRIDES or {}).items():
            ns[k] = v
        cup = sc["objects"][0]; lid = next((o for o in sc["objects"] if o.get("role") == "lid"), None)
        world = {cup["id"]: case.get("cup_pose") or {"pos": list(cup["pos"]), "quat": W.yaw_quat(cup["yaw_deg"])}}
        if lid:
            world[lid["id"]] = case.get("lid_pose") or {"pos": [lid["pos"][0], lid["pos"][1], lid["pos"][2] - 0.0933], "quat": W.yaw_quat(lid["yaw_deg"])}
        ns["T"] = FakeTask(world)
        job = types.SimpleNamespace(task=task, variant=case["variant"], index=0, split="dev")
        ep = KinEp(job, sc, world, pl, ns, cup["id"], lid["id"] if lid else None); pl.ep = ep; pl.log = []
        if case.get("q"):
            for s in ("left", "right"):
                ep.qs[s] = np.asarray(case["q"][s], float)[:7]
        t0 = time.time()
        try:
            res = ns["run_expert"](ep)
        except Exception as e:
            res = {"ok": False, "failure": "exception: " + repr(e)[:300]}
        results.append({"ok": bool(res.get("ok")), "failure": str(res.get("failure"))[:400], "stages": [{k: s.get(k) for k in ("stage", "ok", "failure")} for s in (res.get("stages") or [])],
                        "mix_tried": res.get("mix_tried"), "calls": pl.log, "wall_s": round(time.time() - t0, 1), "max_cup_tilt_deg": round(ep.max_tilt, 2),
                        "final_cup": world[cup["id"]], "final_lid": world.get(lid["id"]) if lid else None})
    return results


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cases", required=True); ap.add_argument("--out", required=True); ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--only", default=""); ap.add_argument("--diag", action="store_true"); ap.add_argument("--override", default=""); ap.add_argument("--respawn-spout", action="store_true"); ap.add_argument("--open-tray", action="store_true"); a = ap.parse_args()
    ap2 = a
    global DIAG, OVERRIDES, RESPAWN, OPEN_TRAY; DIAG = a.diag; RESPAWN = a.respawn_spout; OPEN_TRAY = a.open_tray
    if a.override:
        OVERRIDES = json.loads(a.override)
        OVERRIDES = {k: (tuple(v) if isinstance(v, list) else v) for k, v in OVERRIDES.items()}
    cases = json.loads(Path(a.cases).read_text())
    if a.only:
        keep = set(a.only.split(",")); cases = [c for c in cases if c["id"] in keep]
    svc = CS.PlannerService(); cfg = config.load(); acfg = asset_config("D00864"); layout = HS.layout_for_slots(svc.attach_slots())
    out = {}
    for c in cases:
        out[c["id"]] = run_case(c, svc, cfg, acfg, layout, a.repeats)
        print("CASE", c["id"], [(r["ok"], r["failure"][:90]) for r in out[c["id"]]], flush=True)
        Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print("DRY_DONE", len(out), flush=True)


if __name__ == "__main__":
    main()
