"""In-process xArm-7 station controller for the shared cafe host (crossbot/agents/team/LIVE_CAFE.md contract).

    --bind xarm7_bimanual=station=crossbot.robots.xarm.cafe_station:station?{"profile": "sim-fill-unverified"}

The skills are the existing station primitives of tools/datagen/collect.py (run_station_primitives: look/inspect, pick,
place, press), unchanged and imported in its MULTI mode exactly as tools/datagen/multitable.py does. Nothing is copied:
this module only supplies what the cafe host does not own yet.

* Scene: the cafe's OWN station prims (envs/coffee_lab layout.yaml, build_coffee_lab.py): work cell
  /World/XArmStation/cell (scene.py: table, two xArm-7, wrist and bird-eye D435i mounts), the Magnifica at
  /World/Props/coffee_machine, mug_1 and tray at /World/Props/<id>, the handover marker /World/XArmStation/handover_spot.
  Station frame = scene.py frame; the cafe places it at layout xarm_station.pos with yaw 0 (translation only, as the
  multi-table tables). No second machine, cup or tray is built: pack ids map to the cafe's prims (entities()).
* Stepping: the primitives run in a greenlet. Episode.step() applies the arm targets and yields; the host's next
  controller.step() resumes it with the number of PhysX steps that elapsed (counted by host.on_physics), so time in the
  skills is physics time at the host rate. Trajectories are followed by physics time (no slow-down when several physics
  steps pass per app tick). Rendering requests yield to the host's app update (no render from inside a skill).
  Planner calls block the host loop (sim time pauses for every robot), as in the multi-table scheduler.
* Commands come only from start(cmd) (the host reads the executor directory); results go back from step(). cmd.arm is
  honoured by the primitives (refused, never switched).
* Memory: the launcher's Neo4j database and namespace (CROSSBOT_MEMORY_ENV / CROSSBOT_MEMORY_NS); the station memory
  accepts the shared database only for test:agent_teams:* namespaces.
* Profile "sim-fill-unverified" (Dhruv, first integrated trial): camera-confirmed fill is not an acceptance dependency.
  The skills still report fill only when measured and contents(cup, coffee) only from a measured fill; a press is never
  repeated because fill is unknown (the controller never issues commands). Simulator fill is evaluation-only. Outside the
  profile ("strict", default) the same code runs and reports the same facts.
* Profile "verified-press-assumed-fill" (Dhruv 2026-11-29, cross-bot/state/parallelRun/autonomousCafeAcceptance/brewPolicy;
  decisions in crossbot/robots/xarm/serve_policy.py): a press verified from robot-side sensing, with the cup measured standing in
  the slot, and the machine's full cycle -> brewed_with + assumed_contents(cup, coffee) (assumed=true, measured=false). No
  liquid-level check, no repeat press (a brewed cup is refused), camera fill readings of a brewed cup are not published.
  Place target station_table (xarm_station) = a free perceived table spot; grasp/release/support verification unchanged.

Refusals (no stand-ins): preflight() and setup() refuse when the cafe cup or tray is not an object model the primitives
are validated for, or when the station is not where the layout says. Each refusal names the gap and its owner.
"""
from __future__ import annotations
import json, math, os, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STATION_ROBOT = "xarm7_bimanual"
PROFILES = ("strict", "sim-fill-unverified", "verified-press-assumed-fill")   # the last: Dhruv 2026-11-29 brewPolicy (serve_policy.py)
# object models the primitives (grasp candidates, held-cup collision spheres, spout targets, perception query, fill model)
# are validated for in Isaac: proof runs 788b/788c and the 400-skill data all used the D00864 to-go cup and the flat
# fixture tray (randomize tray 0.40 x 0.28, 8 mm floor, ArUco corner tag)
VALIDATED_CUP = {"asset_id": "D00864", "why": "grasp candidates, held-cup sphere model, spout targets, Cosmos/SAM 3 cup query and fill model are built for the D00864 to-go cup"}
VALIDATED_TRAY = {"kind": "flat tray (procedural box floor + 4 walls)", "floor_m": 0.008, "tag_id": 3,
                  "why": "place-on-tray height assumes an 8 mm floor; walls and rim height come from the layout; the tray pose is read from ArUco id 3"}
# fingers of a side grasp: lowest pad edge below the grasp point (xArm gripper pad half-height, conservative)
PAD_BELOW_GRASP_M = 0.020
PACK_IDS = {"mug_1": "customer_cup", "tray": "serving_tray", "coffee_machine": "espresso_machine", "handover_spot": "handover_coaster",
            "xarm_station": "station_table"}
STATION_TO_PACK = {v: k for k, v in PACK_IDS.items()}


def _layout(path=None):
    import yaml
    p = Path(path) if path else ROOT / "envs" / "coffee_lab" / "layout.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def _station_items(lay):
    return {it["id"]: it for it in lay["xarm_station"]["items"]}


def object_model_gaps(lay):
    """Kit-free check of the cafe's station objects against the validated object models. Returns a list of gaps."""
    gaps = []
    st = lay.get("xarm_station") or {}
    if abs(float(st.get("yaw", 0.0))) > 1e-9:
        gaps.append({"id": "station_yaw", "detail": f"xarm_station yaw {st.get('yaw')} deg: the station frame must be a pure translation (as the multi-table tables)",
                     "owner": "coffee_env layout"})
    items = _station_items(lay)
    cup = items.get("mug_1"); tray = items.get("tray"); mach = items.get("coffee_machine")
    assets = lay.get("assets") or {}
    if cup is None:
        gaps.append({"id": "cup_missing", "detail": "no mug_1 in xarm_station.items", "owner": "coffee_env layout"})
    else:
        a = assets.get(cup["asset"], {})
        ref = " ".join(str(a.get(k, "")) for k in ("url", "path", "desc"))
        if VALIDATED_CUP["asset_id"] not in ref:
            gaps.append({"id": "cup_model", "detail": f"cafe mug_1 is asset '{cup['asset']}' ({a.get('desc', '')}); {VALIDATED_CUP['why']}. "
                         f"Options: (a) layout.yaml mug_1 -> the D00864 to-go cup (same id, validated path); (b) extend the primitives to this "
                         f"handled ceramic mug (grasp yaw off the handle, held model, spout targets, perception query) and prove it in Isaac",
                         "owner": "Dhruv decision; then coffee_env layout (a) or xarmPrimitives (b)"})
    if tray is None:
        gaps.append({"id": "tray_missing", "detail": "no tray in xarm_station.items", "owner": "coffee_env layout"})
    else:
        a = assets.get(tray["asset"], {})
        flat = a.get("source") == "procedural" and "flat" in str(a.get("builder", "") + a.get("desc", "")).lower()
        fid_ = a.get("fiducial") or {}
        if not flat:
            gaps.append({"id": "tray_model", "detail": f"cafe tray is asset '{tray['asset']}' ({a.get('desc', '')}, dims {a.get('dims')}); {VALIDATED_TRAY['why']}",
                         "owner": "Dhruv decision with g1Executor; then coffee_env layout"})
        elif abs(float(a.get("floor", -1)) - VALIDATED_TRAY["floor_m"]) > 1e-6 or not a.get("wall") or len(a.get("dims") or []) != 3:
            gaps.append({"id": "tray_geometry", "detail": f"flat tray must declare dims [L, W, rim height], wall and an 8 mm floor (has dims {a.get('dims')}, floor {a.get('floor')}, wall {a.get('wall')})",
                         "owner": "coffee_env layout"})
        elif int(fid_.get("id", -1)) != VALIDATED_TRAY["tag_id"] or not fid_.get("xy"):
            gaps.append({"id": "tray_tag", "detail": f"flat tray must carry ArUco id {VALIDATED_TRAY['tag_id']} with its xy in the tray frame (has {fid_})",
                         "owner": "coffee_env layout"})
        else:
            cl_ = tray_clearance(a)
            if not cl_["ok"]:
                gaps.append({"id": "tray_clearance", "detail": f"cup placement clearance on the tray too small: {cl_}", "owner": "xarmPrimitives"})
    if mach is None or (assets.get(mach["asset"], {}).get("builder") != "coffee_station.build_magnifica"):
        gaps.append({"id": "machine_model", "detail": "coffee_machine must be the procedural articulated Magnifica (pressable buttons)", "owner": "coffee_env layout"})
    elif [round(float(v), 4) for v in mach["pos"]] != [-0.72, -0.036] or abs(float(mach.get("facing", 0.0))) > 1e-9:
        gaps.append({"id": "machine_pose", "detail": f"machine at {mach['pos']} facing {mach.get('facing')}: primitives are proven at (-0.72, -0.036) facing 0 "
                     "(geometry would follow, but reach is unproven elsewhere)", "owner": "xarmPrimitives"})
    return gaps


def tray_clearance(tray_asset, cup_top_d=0.0751, grasp_z=0.062, min_gap_m=0.03):
    """Kit-free clearance of a cup set down at the tray centre (where place targets the remembered tray pose):
    horizontal gap from the cup rim to the inner walls, and height of the lowest finger-pad edge of the side grasp above the
    rim top. The planner checks the real collision geometry (walls at their declared height) on every plan; this only
    refuses trays where the cup cannot fit at all."""
    L, W, H = [float(v) for v in tray_asset["dims"]]; wall = float(tray_asset["wall"]); floor = float(tray_asset.get("floor", 0.008))
    gap = min(L / 2 - wall, W / 2 - wall) - cup_top_d / 2
    pad_above_rim = (floor + grasp_z - PAD_BELOW_GRASP_M) - H
    return {"ok": gap >= min_gap_m, "cup_rim_to_inner_wall_m": round(gap, 4), "inner_half_extents_m": [round(L / 2 - wall, 4), round(W / 2 - wall, 4)],
            "rim_height_above_table_m": H, "lowest_pad_edge_above_rim_top_m": round(pad_above_rim, 4),
            "note": "pads below the rim top are fine when the cup sits mid-tray (walls are >= gap away); the planner checks the walls"}


def preflight(profile: str = "strict", layout: str = None, **_):
    """Kit-free readiness reason for the cafe host (None = ready). Checks the profile, the memory environment and the cafe
    station objects against the validated object models."""
    if profile not in PROFILES:
        return f"xarm station: unknown profile {profile!r} (one of {PROFILES})"
    ns = os.environ.get("CROSSBOT_MEMORY_NS", "")
    if not os.environ.get("CROSSBOT_MEMORY_ENV") or not ns.startswith("test:agent_teams:"):
        return ("xarm station: the launcher's memory database and namespace are not set in this process "
                "(CROSSBOT_MEMORY_ENV and CROSSBOT_MEMORY_NS=test:agent_teams:*); owner core launcher")
    try:
        import greenlet  # noqa: F401
    except Exception as e:
        return f"xarm station: greenlet not importable in this Python ({e}); install it in the Isaac python"
    try:
        gaps = object_model_gaps(_layout(layout))
    except Exception as e:
        return f"xarm station: cannot read envs/coffee_lab/layout.yaml: {type(e).__name__}: {e}"
    if gaps:
        return "xarm station: " + " | ".join(f"[{g['id']}] {g['detail']} (owner: {g['owner']})" for g in gaps)
    return None


class _Driver:
    """Greenlet bridge: the skill greenlet yields at every physics step it needs; the host resumes it from step()."""

    def __init__(self):
        import greenlet
        self.greenlet = greenlet
        self.main = None; self.g = None; self.phys = 0; self.seen = 0; self.want = "physics"; self.started = False

    def wait(self, kind="physics"):
        """Called inside the skill greenlet. Returns the number of physics steps that elapsed (>= 1 for 'physics')."""
        self.want = kind
        return self.main.switch(kind)

    def resume(self):
        """Called from the host thread (controller.step). Resumes the greenlet when what it waits for has happened."""
        el = self.phys - self.seen
        if self.want == "physics" and el < 1:
            return None
        self.seen = self.phys
        self.main = self.greenlet.getcurrent()
        if not self.started:              # first switch starts run() (it takes no arguments)
            self.started = True
            return self.g.switch()
        return self.g.switch(el)


class _CafeTask:
    """The CoffeeStationTask surface the primitives use, on the cafe's own prims (station frame = world - offset)."""

    def __init__(self, stage, offset, machine_path, cup_prim, cup_body, task_path):
        import numpy as np
        self.stage = stage; self.offset = np.asarray(offset, float).reshape(3)
        self.machine_path = machine_path; self.task_path = task_path; self.root = "/World/XArmStation/cell"
        self._body = {cup_prim: cup_body}

    def button_travel(self):
        import coffee_station as cs
        return {lab: max(0.0, -dz) for lab, (dz, _) in cs.button_states(self.stage, self.machine_path + "/asset").items()}

    def body_pose(self, path):
        from omni.physx import get_physx_interface
        t = get_physx_interface().get_rigidbody_transformation(self._body.get(path, path))
        x, y, z, w = t["rotation"]
        return {"pos": [float(v) - float(o) for v, o in zip(t["position"], self.offset)], "quat": [float(w), float(x), float(y), float(z)]}


def _rigid_body_under(stage, path):
    from pxr import Usd, UsdPhysics
    p = stage.GetPrimAtPath(path)
    if not p:
        return None
    for q in Usd.PrimRange(p):
        if q.HasAPI(UsdPhysics.RigidBodyAPI):
            return q.GetPath().pathString
    return None


class CafeStation:
    robot = STATION_ROBOT
    skills = ("inspect", "look", "pick", "place", "press")

    def __init__(self, host, profile="strict", planner_host="100.104.2.79", planner_port=18735, layout=None, cosmos_url="http://100.104.2.79:8001",
                 sim_reads_baseline=False, person_watch_s=2.0):
        if profile not in PROFILES:
            raise ValueError(f"unknown profile {profile!r}")
        self.host, self.profile, self.layout_path = host, profile, layout
        self.planner = (planner_host, int(planner_port)); self.cosmos_url = cosmos_url
        # strict by default: every simulator cup/machine read inside the primitives refuses (SimReadRefused); True only for
        # the labelled baseline (reported active by crossbot.robots.xarm.sim_reads.report)
        self.sim_reads_baseline = bool(sim_reads_baseline)
        # E4: anonymous person sightings from the bird-eye camera while idle (0 disables); see crossbot.robots.xarm.person_watch
        self.person_watch_s = float(person_watch_s or 0.0); self.person_watch = None
        self.CL = None; self.drv = None; self.ep = None; self.srv_state = {"ready": {}, "pending": [], "result": None, "stop": False}
        self.busy = None; self.state = "setup"; self.failure = None; self._entities = {}; self.sc = None; self.job = None; self._phys0 = 0
        self.tray_clearance = None; self.cup_start_override = None

    # ------------------------------------------------------------------ host contract
    def setup(self, stage, world, lab_frame):
        lay = _layout(self.layout_path)
        gaps = object_model_gaps(lay)
        if gaps:
            from crossbot.agents.team.core.cafe_host_core import BindingError
            raise BindingError("xarm station: " + " | ".join(f"[{g['id']}] {g['detail']}" for g in gaps))
        import numpy as np
        st = lay["xarm_station"]; items = _station_items(lay)
        off = np.array([float(st["pos"][0]), float(st["pos"][1]), 0.0])
        CL = self._import_collect()
        self.CL = CL
        import scene, coffee_station as cs
        from crossbot.datagen import multitable as MT, randomize, config
        # the café station may be a setup variant (layout xarm_station.setup, e.g. the lowered 0.784 m top); the controller,
        # the planner and the stage must use the same one (CROSSBOT_SETUP), otherwise every target is off by the height change
        want_top = float(json.loads((Path(__file__).resolve().parents[3] / st["setup"]).read_text(encoding="utf-8"))["table"]["top_height"])
        have_top = float(scene.SETUP["table"]["top_height"]); have_geo = float(randomize.load_setup()["table"]["top_height"])
        if abs(have_top - want_top) > 1e-6 or abs(have_geo - want_top) > 1e-6:
            from crossbot.agents.team.core.cafe_host_core import BindingError
            raise BindingError(f"xarm station: station top {have_top} m (scene) / {have_geo} m (datagen) differs from the layout's "
                               f"{st['setup']} ({want_top} m): set CROSSBOT_SETUP to that file for the host and the planner")
        from d435i_rig import D435iRig
        mach = items["coffee_machine"]
        geo = MT.table_geometry(float(mach["pos"][0]), float(mach["pos"][1]), float(mach.get("facing", 0.0)))
        geo["stand"] = cs.stand_pose(scene.SETUP)
        root = "/World/XArmStation/cell"
        arms = {s: f"{root}/{s}" for s in scene.SETUP["arms"]}
        for s, p in arms.items():
            if not stage.GetPrimAtPath(p):
                raise RuntimeError(f"xarm station: arm prim {p} missing in the cafe stage")
        from crossbot.datagen import sim_fidelity as _SF
        self.sim_fidelity = _SF.apply(stage, list(arms.values()))      # SIM-ONLY 64/4 solver iterations (labelled, Dhruv 2026-11-29 16:28)
        cup_prim = "/World/Props/mug_1"; tray_prim = "/World/Props/tray"
        cup_body = _rigid_body_under(stage, cup_prim)
        if cup_body is None:
            raise RuntimeError(f"xarm station: no rigid body under {cup_prim}")
        T = _CafeTask(stage, off, "/World/Props/coffee_machine", cup_prim, cup_body, "/World/Props")
        cps = scene.camera_poses(root)
        rigs = {n: D435iRig(stage, f"{pp}/d435i_{n}", pos, q, fps=CL.REC_HZ, seed=4100 + k) for k, (n, (pp, pos, q)) in enumerate(cps.items())}
        rig_nominal = {n: (pos, q) for n, (pp, pos, q) in cps.items()}
        S = randomize.SceneSampler(CL.cfg, geo)
        # install the context into collect's globals (as multitable.install)
        # Execution knobs: the set every validated station run used (configs/xarm/station_fix.json). Until e2ediag_7 this was {},
        # so the cafe ran without approach_plans (far IK branch: joint 1 to 165 deg into the machine, F7-2) and plan_retry.
        # CROSSBOT_XARM_FIX (JSON) replaces it for a labelled diagnostic; "{}" reproduces e2ediag_7.
        self.fix = station_fix()
        CL.FIX = dict(self.fix); CL.geo, CL.S, CL.T, CL.arms, CL.rigs, CL.rig_nominal = geo, S, T, arms, rigs, rig_nominal
        _plain_call = CL.pl.__dict__.get("_plain_call") or CL.pl.call; CL.pl._plain_call = _plain_call; ctl_ = self   # wrap once

        def _retry_call(op, **kw):
            """FIX plan_retry (as tools/datagen/multitable.py _retry_call): a plan_* request that failed WITHOUT a reason
            (status None: cuRobo found no trajectory this time) is sent again unchanged, up to N times. Refusals with a
            status text are never retried; every returned plan passed the planner's own checks. Counted per command."""
            r_ = _plain_call(op, **kw); k_ = 0
            if op == "plan_pose" and isinstance(r_, dict) and str(r_.get("how") or "").startswith("plan_pose (unranked"):    # fixBuild3w
                CL._fallback("XARM-POSE-UNRANKED", "plan_pose", "no ranked IK solution plannable (%s); cuRobo plan_pose (inside the joint windows)" % str(r_.get("ranked"))[:160])
            n_ = int((CL.FIX or {}).get("plan_retry", 0) or 0) if op in ("plan_waypoints", "plan_pose", "plan_grasp") else 0
            while k_ < n_ and isinstance(r_, dict) and not r_.get("success") and str(r_.get("status") or r_.get("error") or "none").lower() == "none":
                r_ = _plain_call(op, **kw); k_ += 1
            if k_ and isinstance(r_, dict):
                r_["plan_retries"] = k_; ctl_.plan_retries.append({"op": op, "retries": k_, "ok": bool(r_.get("success"))})
            return r_
        self.plan_retries = []
        CL.pl.call = _retry_call
        CL.ENV_OFFSET = off
        C = CL.C
        from isaacsim.core.experimental.prims import Articulation, XformPrim

        class LocalArm(C.ArmController):
            def tcp_pose(self_):
                t, q, p = super().tcp_pose(); return t - off, q, p - off
        CL._make_ctl = lambda path: LocalArm(Articulation(path), XformPrim(f"{path}/gripper/xarm_gripper_base_link"))
        # scene dict: the sampler's structure for make_coffee, every pose replaced by the cafe's (truth: evaluation only)
        job = config.Job("cup_place", "make_coffee", 788, config.split_of("cup_place", "make_coffee", 788, CL.cfg["splits"]))
        sc = S.sample(job)
        if "error" in sc:
            raise RuntimeError(f"xarm station: scene structure from the sampler failed: {sc['error']}")
        top = float(geo["top"]); cup = next(o for o in sc["objects"] if o.get("role") == "target")
        ci = items["mug_1"]          # layout pose (evaluation truth only; the skills perceive the cup)
        ov_ = os.environ.get("CROSSBOT_XARM_CUP_START_XY")
        if ov_:
            # LABELLED DIAGNOSTIC (e2eDiag8 why788Worked): start the cup at another station-frame spot (e.g. the scene-788 spot
            # -0.329,-0.113, 0.514 m from the left arm base) to separate the cup position from the code as the cause of a pick
            # failure. Scene change only (the cup prim's start translate); the skills still perceive the cup. Never thesis evidence.
            from pxr import Gf, UsdGeom
            xy_ = [float(v) for v in ov_.split(",")[:2]]
            xf_ = UsdGeom.Xformable(stage.GetPrimAtPath(cup_prim)); tr_op = next((o_ for o_ in xf_.GetOrderedXformOps() if o_.GetOpType() == UsdGeom.XformOp.TypeTranslate), None)
            if tr_op is None:
                raise RuntimeError("CROSSBOT_XARM_CUP_START_XY: %s has no translate op" % cup_prim)
            old_ = tr_op.Get(); z_ = float(old_[2]) if old_ is not None else float(top) + float(off[2])
            tr_op.Set(Gf.Vec3d(xy_[0] + float(off[0]), xy_[1] + float(off[1]), z_))
            self.cup_start_override = {"station_xy": xy_, "layout_xy": [float(ci["pos"][0]), float(ci["pos"][1])],
                                       "label": "DIAGNOSTIC: cup start pose overridden by CROSSBOT_XARM_CUP_START_XY (scene change; not thesis evidence)"}
            ci = dict(ci, pos=xy_)
        cup = dict(cup, id="mug_1", pos=[float(ci["pos"][0]), float(ci["pos"][1]), top], yaw_deg=float(ci.get("facing", 0.0)))
        cup["asset"] = dict(cup.get("asset") or {}, fill=None, fillFraction=None, note="cafe prim; simulator fill not driven (profile: fill measured by cameras only)")
        objs = [cup]
        for mid in ("mug_2", "mug_3"):
            if mid in items:
                it = items[mid]; dm = (lay["assets"].get(it["asset"]) or {}).get("dims") or [0.121, 0.081, 0.097]
                objs.append({"id": mid, "family": "ceramic_mug", "kind": "mug", "dims": {"d": float(max(dm[0], dm[1])), "h": float(dm[2])}, "mass": float(it.get("mass", 0.3)),
                             "pos": [float(it["pos"][0]), float(it["pos"][1]), top], "yaw_deg": float(it.get("facing", 0.0)), "role": "distractor",
                             "grasp": {"width": 0.081, "z": 0.05, "approach": "top", "axis_yaw_free": 1.0}, "asset": {}})
        tr = items["tray"]; hs = st.get("handover_spot") or {"pos": [0.0, 0.10], "radius": 0.06}
        sc["objects"] = objs; sc.pop("lid", None)
        ta = lay["assets"][tr["asset"]]; tfid = ta.get("fiducial") or {}
        # Tray frame (e2ediag_1..3a: the tray centre was perceived 0.26 m off, at (0.41, 0.10) instead of (0.35, -0.15)): the layout
        # declares the flat tray in its BUILD frame (x = depth 0.329, y = long side 0.448; the builder turns it by front_yaw), while
        # the station's tray frame has +x along `facing` = the long side (crossbot.datagen.randomize.G1_FLAT_TRAY: size
        # [0.448, 0.329], tag_xy [0.1553, 0.0953], the tray validated in the lowered-station runs). Rotate dims and the sticker
        # position by -front_yaw; the sticker's own yaw must then be 0 in the tray frame (tag_in_parent assumes it).
        fy_ = float(ta.get("front_yaw", 0.0)); c_, s_ = math.cos(math.radians(-fy_)), math.sin(math.radians(-fy_))
        dims_ = [float(v) for v in ta["dims"]]
        if int(round(fy_ / 90.0)) % 2:
            dims_ = [dims_[1], dims_[0], dims_[2]]
        txy_ = None
        if tfid.get("xy"):
            a_, b_ = float(tfid["xy"][0]), float(tfid["xy"][1]); txy_ = [round(c_ * a_ - s_ * b_, 6), round(s_ * a_ + c_ * b_, 6)]
            rel_ = (float(tfid.get("yaw", 0.0)) - fy_ + 180.0) % 360.0 - 180.0
            if abs(rel_) > 1e-6:
                from crossbot.agents.team.core.cafe_host_core import BindingError
                raise BindingError(f"cafe tray sticker yaw {tfid.get('yaw')} deg is {rel_:.1f} deg off the tray's long axis (front_yaw {fy_}): "
                                   "tag_in_parent assumes 0; declare it or extend crossbot.perception.fiducials.tag_in_parent")
        sc["fixtures"] = {"tray": {"pos": [float(tr["pos"][0]), float(tr["pos"][1]), top], "size": dims_,
                                   "yaw_deg": float(tr.get("facing", 0.0)), "floor": float(ta.get("floor", 0.008)), "wall": float(ta["wall"]),
                                   "tag_xy": txy_, "source": "layout.yaml (cafe flat tray), build frame turned by -front_yaw %.0f deg" % fy_},
                          "handover_spot": {"pos": [float(hs["pos"][0]), float(hs["pos"][1]), top], "radius": float(hs.get("radius", 0.06))}}
        sc["goal"] = dict(sc["goal"], xy=[float(hs["pos"][0]), float(hs["pos"][1])], z_base=top)
        sc["open_cup"] = True; sc["cafe"] = {"station_offset_world_m": off.tolist(), "prims": {"cup": cup_body, "tray": tray_prim}, "profile": self.profile}
        self.tray_clearance = tray_clearance(ta, cup_top_d=float(cup["dims"].get("top_d", 0.0751)), grasp_z=float((cup.get("grasp") or {}).get("z", 0.062)))
        if CL.FIDUCIALS:
            from crossbot.perception import fiducials as FID
            sc_tags = json.loads(json.dumps(sc, default=list))
            if tfid.get("id") is not None:      # the cafe tray carries its own tag 3 (parented to the tray body): never add a second one
                sc_tags["fixtures"].pop("tray", None)
            sc["fiducials"] = FID.add_tags(stage, "/World/XArmStation/fiducials", geo, sc_tags, ROOT / "assets" / "fiducials")
            sc["fiducials_note"] = "machine tags 0/1 and handover tag 2 added by the station; tray tag 3 is the cafe tray's own sticker (%s)" % (tfid or "none declared")
        self.sc = sc; self.job = job
        self._entities = {"mug_1": cup_prim, "tray": tray_prim, "coffee_machine": "/World/Props/coffee_machine",
                          "handover_spot": "/World/XArmStation/handover_spot", "xarm_station": "/World/XArmStation"}
        self.host.on_physics(self._on_physics)
        self.state = "idle"        # the Episode (articulation views) and the skill greenlet start at the first step after play

    def start(self, cmd):
        if self.state not in ("idle",):
            return {"success": False, "failure_reason": f"xarm station not ready ({self.state}: {self.failure})", "fallbacks": []}
        self.srv_state["pending"].append(dict(cmd)); self.busy = cmd; self.srv_state["result"] = None
        return None

    def _ensure_runtime(self):
        if self.drv is not None or self.host_phys_steps() < 1:
            return
        self.ep = self.CL.Episode(self.job, self.sc, None)
        self.ep.fill_dynamic = False; self.ep.fill_fraction = None      # cafe cup prim: no simulated brew payload is written
        self._install_runtime()
        self.drv.phys = self._phys0

    def host_phys_steps(self):
        return self._phys0

    def step(self, sim_t, dt):
        try:
            self._ensure_runtime()
        except Exception as e:
            self.failure = f"runtime start: {type(e).__name__}: {e}"; self.state = "failed"
        dead = self.drv is not None and self.drv.g is not None and self.drv.g.dead
        if self.drv is None or dead:
            if self.busy is not None and (dead or self.state == "failed"):
                self.busy = None
                return {"success": False, "failure_reason": f"station skill runtime not running: {self.failure}",
                        "fallbacks": [{"id": "XARM-RUNTIME", "where": "cafe_station", "why": str(self.failure)[:400]}]}
            return None
        try:
            self.drv.resume()
        except Exception as e:
            self.failure = f"{type(e).__name__}: {e}"; self.state = "failed"
            traceback.print_exc()
        r = self.srv_state.get("result")
        if r is not None and self.busy is not None:
            self.srv_state["result"] = None; self.busy = None
            return r
        return None

    def cameras(self):
        rigs = getattr(self.CL, "rigs", None) or {}
        return [f"{rg.path}/color" for rg in rigs.values()]

    def ready(self):
        d = dict(self.srv_state.get("ready") or {})
        d.setdefault("catalog", {"skills": ["inspect", "pick", "place", "press"],
                                 "params": {"inspect": ["target"], "pick": ["object", "for_target"], "place": ["object", "target"], "press": ["device", "button"]},
                                 "cmd_arm": "cmd.arm is honoured; the call is refused (never switched) when that arm cannot reach"})
        d["sim_fidelity"] = getattr(self, "sim_fidelity", None)
        d.update({"skills": list(self.skills), "state": "busy" if self.busy else self.state, "profile": self.profile,
                  "robot_pose_lab": (self.sc or {}).get("cafe", {}).get("station_offset_world_m"),
                  "pose_source": "declared station mount (envs/coffee_lab layout.yaml xarm_station.pos, yaw 0)",
                  "entity_aliases": dict(PACK_IDS, **(d.get("entity_aliases") or {})),
                  "tray_model": ((self.sc or {}).get("fixtures") or {}).get("tray"), "tray_clearance": self.tray_clearance,
                  "diagnostic_cup_start": self.cup_start_override,
                  "fill_acceptance": {"strict": "fill reported only when measured",
                                      "sim-fill-unverified": "not required (profile sim-fill-unverified); fill reported only when measured",
                                      "verified-press-assumed-fill": "ASSUMED after a verified press with the cup measured in the slot and the full machine cycle "
                                                                     "(assumed_contents, never measured; no liquid-level check; a brewed cup is never pressed again)"}[self.profile]})
        if self.person_watch is not None:
            t_ = (self.ep.k / self.CL.PHYS_HZ) if self.ep is not None else 0.0
            d["person_observations"] = self.person_watch.observations(t_)
            d["person_watch"] = self.person_watch.status()
        if self.failure:
            d["failure"] = self.failure
        return d

    def entities(self):
        return dict(self._entities)

    def stop(self):
        self.srv_state["stop"] = True
        if self.drv is not None and self.drv.g is not None and not self.drv.g.dead:
            try:
                self.drv.g.throw(self.drv.greenlet.GreenletExit)
            except Exception:
                pass

    # ------------------------------------------------------------------ internals
    def _on_physics(self, dt):
        self._phys0 += 1
        if self.drv is not None:
            self.drv.phys += 1

    def _import_collect(self):
        for p in (ROOT, ROOT / "tools" / "envs", ROOT / "tools" / "datagen"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        os.environ["CROSSBOT_MULTITABLE"] = "1"
        for k, v in (("CROSSBOT_PRIMITIVES", "1"), ("CROSSBOT_PERCEIVED", "1"), ("CROSSBOT_FIDUCIALS", "1"), ("CROSSBOT_TRAY_SUPPORT", "flat_v2"),
                     ("CROSSBOT_MEMORY_WRITER", STATION_ROBOT), ("CROSSBOT_COSMOS_URL", self.cosmos_url)):
            os.environ.setdefault(k, v)
        os.environ["CROSSBOT_LIVE_DIR"] = str(Path(self.host.run_dir) / "station_internal")
        os.environ["CROSSBOT_RUN_PROFILE"] = self.profile
        if self.sim_reads_baseline:
            os.environ["CROSSBOT_SIM_READS_BASELINE"] = "1"
        else:
            os.environ.pop("CROSSBOT_SIM_READS_BASELINE", None)
        for k_ in ("CROSSBOT_PLACE_GRASPS_BASELINE", "CROSSBOT_CUP_SIZE_CATALOGUE"):   # other baselines never on in the cafe
            os.environ.pop(k_, None)
        if self.profile in ("sim-fill-unverified", "verified-press-assumed-fill"):   # no post-brew look-in motion; fill unknown / ASSUMED;
            os.environ["CROSSBOT_POST_BREW_LOOK"] = "0"  # press emits brewed_with(coffee_machine, mug_1) only from measured press + cup measured in the slot
        argv = sys.argv
        sys.argv = [argv[0], "--port", str(self.planner[1]), "--planner-host", self.planner[0], "--then-tray", "--open-cup", "--no-record",
                    "--out", str(Path(self.host.run_dir) / "station_internal" / "collect_out")]
        try:
            import collect as CL
        finally:
            sys.argv = argv
        CL.PHYS_HZ = int(self.host.physics_hz); CL.SUB = max(1, CL.PHYS_HZ // CL.REC_HZ)
        return CL

    def _install_runtime(self):
        CL = self.CL; drv = _Driver(); self.drv = drv; st = self.srv_state; ctl = self
        if self.person_watch_s > 0 and self.person_watch is None:
            from crossbot.robots.xarm.person_watch import PersonWatch
            off = ((self.sc or {}).get("cafe") or {}).get("station_offset_world_m") or [0.0, 0.0, 0.0]
            self.person_watch = PersonWatch(period_s=self.person_watch_s, offset_xy=off[:2])

        def cafe_step(ep, n=1):
            left = int(n)
            while left > 0:
                for s, (q, g) in ep.tgt.items():
                    ep.ctl[s].apply(q, g)
                el = drv.wait("physics") or 1
                tcb = getattr(ep, "trace_cb", None)          # scoring-only grasp trace (CROSSBOT_GRASP_TRACE=1 diagnostic runs)
                for _ in range(el):
                    ep.k += 1
                    if tcb is not None:
                        tcb(ep)
                    if ep.tilt_guard.active and ep.obj_path and ep.k % 2 == 0:
                        ep.accel.update(ep.k / CL.PHYS_HZ, CL._tilt_pose(ep)["pos"], ep.phase)
                    if ep.k % CL.SUB == 0:
                        ep.record()
                left -= el

        def cafe_follow(ep, side, traj, grip, settle_s=CL.SETTLE_MAX_S):
            import numpy as np
            CL.check_travel(ep, side, traj)          # F-SWING: refuse a large reconfiguration before any motion
            ep.acting = side
            if grip > 0.2 and (getattr(ep, "grip_hold", None) or {}).get(side) is not None:
                grip = ep.grip_hold[side]
            q = np.array(traj["q"]); dt = float(traj["dt"]); total = dt * len(q); k0 = ep.k
            while True:
                t = (ep.k - k0) / CL.PHYS_HZ
                if t >= total:
                    break
                i = min(int(t / dt), len(q) - 1); f = t / dt - i; nxt = q[min(i + 1, len(q) - 1)]
                ep.tgt[side] = (q[i] + (nxt - q[i]) * f, grip); cafe_step(ep, 1)
            ep.tgt[side] = (q[-1], grip)
            try:
                ep.settle(side, settle_s)
            except CL.TrackingError as e:
                rec = back_out(ep, side, q, grip)
                ep.recovery = rec
                raise CL.TrackingError(f"{e}; recovery: {rec['summary']}") from None

        def back_out(ep, side, q_cmd, grip):
            """After a TrackingError the arm stood still against the unreached target and the drive kept pushing (e2ediag_7: the
            left arm stayed against the machine after the 565 s pick; every later look, return_home and approach planned from that
            state failed: 11x 'no plannable look pose', 4x 'Planning to approach pose failed'). Stop pushing (hold the measured
            joints), then retrace the commanded path backwards from the waypoint nearest the measured joints to the path's start,
            the state the arm came from, at BACKOUT_DEG_S. If the arm does not get back within TRACK_FAIL_DEG it is held where it is."""
            import numpy as np
            qa = np.asarray(ep.q(side), float); n = qa.shape[0]
            ep.tgt[side] = (qa.copy(), grip); cafe_step(ep, max(1, int(0.2 * CL.PHYS_HZ)))
            qa = np.asarray(ep.q(side), float); qc = np.asarray(q_cmd, float)[:, :n]
            j = int(np.argmin(np.abs(qc - qa[None, :]).max(1)))
            path = [qa] + [qc[i] for i in range(j, -1, -1)]
            step_max = math.radians(BACKOUT_DEG_S) / CL.PHYS_HZ
            for a_, b_ in zip(path[:-1], path[1:]):
                m_ = max(1, int(math.ceil(float(np.abs(b_ - a_).max()) / step_max)))
                for i_ in range(1, m_ + 1):
                    ep.tgt[side] = (a_ + (b_ - a_) * i_ / m_, grip); cafe_step(ep, 1)
            prev = None; err = 0.0
            for _ in range(int(1.0 * CL.PHYS_HZ / CL.SUB)):
                err = float(np.max(np.abs(np.degrees(qc[0] - np.asarray(ep.q(side), float)))))
                if err < CL.SETTLE_TOL_DEG or (prev is not None and prev - err < 0.002):
                    break
                prev = err; cafe_step(ep, CL.SUB)
            ok = err <= CL.TRACK_FAIL_DEG
            if not ok:
                ep.tgt[side] = (np.asarray(ep.q(side), float), grip)
            return {"ok": ok, "residual_deg": round(err, 2), "from_waypoint": j, "waypoints": int(len(qc)), "phase": ep.phase,
                    "summary": ("backed out along the commanded path to its start (residual %.1f deg)" % err) if ok else
                               ("could not back out (%.1f deg from the path start); arm held where it stopped" % err)}

        CL.Episode.step = cafe_step; CL.Episode.follow = cafe_follow

        class _Render:
            @staticmethod
            def render():
                drv.wait("app")          # the host's app update renders every render product
        CL.RenderingManager = _Render

        class CafeServer(CL.PrimitiveServer):
            def _write(self, name, obj):
                if name == "ready.json":
                    st["ready"] = json.loads(json.dumps(obj, default=str))

            def next(self, ep, timeout_sim_s=1e12):
                self._write("ready.json", {"executor": "xarm7_bimanual_station", "mode": "primitives", "primitives": list(self.PRIMS),
                                           "skills": dict(CL.SKILLS_SPEC, inspect=CL.CATALOG_INSPECT), "entity_aliases": CL.ENTITY_ALIASES,
                                           "memory_namespace": self.ns, "sim_t": ep.k / CL.PHYS_HZ, "execution_knobs": dict(ctl.fix)})
                while True:
                    if st["stop"]:
                        return None
                    if st["pending"]:
                        cmd = st["pending"].pop(0); cmd.setdefault("seq", "%04d" % (len(self.log) + 1))
                        cmd["_t0"] = time.time(); cmd["_k0"] = ep.k
                        return cmd
                    ep.step(CL.SUB)
                    pw = ctl.person_watch
                    if pw is not None:                # idle only: a bird-eye frame for the person check, SAM 3 runs in a worker thread
                        pw.poll(); t_ = ep.k / CL.PHYS_HZ
                        if pw.due(t_):
                            try:
                                pw.submit(t_, CL.rig_frames(["bird_eye"], ep=ep, cycles=2)["bird_eye"])
                            except Exception as ex_:
                                pw.last_t = t_; pw.note_error(ex_)

            def result(self, cmd, ok, why=None, **kw):
                if ctl.plan_retries:             # FIX plan_retry: which planner requests were resent during this command
                    kw = dict(kw, plan_retries=list(ctl.plan_retries)); ctl.plan_retries.clear()
                res = dict(seq=cmd.get("seq"), robot=cmd.get("robot"), skill=cmd.get("skill"), params=cmd.get("params"), success=bool(ok),
                           failure_reason=why, t_wall=time.time(), profile=ctl.profile, **kw)
                res = json.loads(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
                for f_ in res.get("facts") or []:      # cafe results always use the cafe's pack ids (one id per physical object)
                    for k_ in ("s", "o"):
                        if isinstance(f_.get(k_), str) and f_[k_] in STATION_TO_PACK:
                            f_[k_] = STATION_TO_PACK[f_[k_]]
                self.log.append(res); st["result"] = res
        CL.PrimitiveServer = CafeServer

        def run():
            try:
                return CL.run_station_primitives(ctl.ep)
            except drv.greenlet.GreenletExit:
                return None
            except Exception as e:
                ctl.failure = f"{type(e).__name__}: {e}"; ctl.state = "failed"
                if ctl.busy is not None and st.get("result") is None:
                    st["result"] = {"success": False, "failure_reason": f"station skill runtime raised {type(e).__name__}: {e}",
                                    "fallbacks": [{"id": "XARM-RUNTIME", "where": "run_station_primitives", "why": traceback.format_exc()[-600:]}]}
                return None
        drv.g = drv.greenlet.greenlet(run)
        drv.main = drv.greenlet.getcurrent()



BACKOUT_DEG_S = 30.0          # joint speed of the back-out after a TrackingError (slow: the arm may still touch what stopped it)
STATION_FIX_FILE = Path(__file__).resolve().parents[3] / "configs" / "xarm" / "station_fix.json"


def station_fix() -> dict:
    """The station's execution knobs (configs/xarm/station_fix.json `fix`); CROSSBOT_XARM_FIX (JSON object) replaces them."""
    raw = os.environ.get("CROSSBOT_XARM_FIX")
    if raw is not None:
        v = json.loads(raw)
        if not isinstance(v, dict):
            raise ValueError("CROSSBOT_XARM_FIX must be a JSON object")
        return v
    return dict(json.loads(STATION_FIX_FILE.read_text(encoding="utf-8"))["fix"])


def zero_rule_items(kwargs: dict) -> list:
    """Zero-rule items of the xArm station for the run's binding kwargs (contract: crossbot.agents.team.core.zero_rule; must stay
    importable without Isaac). "active" = this rule / simulator read / fallback can run in this configuration. The station
    (CafeStation.setup) clears CROSSBOT_PLACE_GRASPS_BASELINE and CROSSBOT_CUP_SIZE_CATALOGUE and sets CROSSBOT_SIM_READS_BASELINE
    only from kwargs['sim_reads_baseline'], so the items below follow the kwargs alone."""
    k = dict(kwargs or {})
    base = bool(k.get("sim_reads_baseline", False))
    profile = str(k.get("profile", "strict"))
    return [
        {"id": "F11", "name": "xarm_simulator_read", "active": base, "kind": "sim_read",
         "detail": ("sim_reads_baseline=true: primitives may read the simulated cup/liquid (each read listed as F11)" if base else
                    "strict: cup pose from RGB-D + Cosmos + SAM 3 or joint FK x in-hand offset; a simulated cup read raises SimReadRefused; "
                    "place verified by re-perception; tilt limit assumes a full cup; table obstacles from bird-eye depth")},
        {"id": "F8", "name": "xarm_pick_without_grasp", "active": False, "kind": "rule",
         "detail": "pick grasps, lifts and verifies by finger encoders (+ effort, + camera when visible); reach-only pick only under CROSSBOT_PLACE_GRASPS_BASELINE, cleared in the cafe"},
        {"id": "F9", "name": "xarm_hidden_cup_target_standin", "active": False, "kind": "rule",
         "detail": "cup hidden under the brew head: proprioceptive release estimate only; no estimate = place not verified"},
        {"id": "XP1", "name": "xarm_press_without_effort", "active": base, "kind": "rule",
         "detail": "press contact needs a joint-effort reading" + (" (baseline: kinematic push-back alone accepted)" if base else "")},
        {"id": "XS1", "name": "xarm_cup_size_prior", "active": base, "kind": "prior",
         "detail": "catalogue cup size is only the obstacle model before the first depth measurement; pick refuses until the size is measured"
                   + (" (baseline: catalogue size accepted for grasping)" if base else "")},
        {"id": "XF1", "name": "xarm_brew_inferred_without_fill_check", "active": profile == "sim-fill-unverified", "kind": "rule",
         "detail": "profile %s: brew evidenced by the sensed press + cup sensed in the slot + the machine's spec brew time; fill is not "
                   "camera-verified (liquid is not simulated as particles). Profile 'strict' cannot evidence a brew in the cafe: no liquid is "
                   "written into the cafe cup, so the post-brew look-in (never run in Isaac) would measure an empty cup (no contents fact) "
                   "and strict emits no brewed_with" % profile},
        {"id": "XA1", "name": "xarm_fill_assumed_after_verified_press", "active": profile == "verified-press-assumed-fill", "kind": "assumption",
         "detail": "profile verified-press-assumed-fill (Dhruv 2026-11-29 brewPolicy): after a press verified from fingertip travel (kinematics) "
                   "and push force (joint efforts) with the cup measured standing in the slot, and the machine's specified cycle, the station "
                   "writes assumed_contents(cup, coffee) with assumed=true, measured=false. No liquid-level check; camera fill readings of a "
                   "brewed cup are kept in the result's measurements, not published as facts; a brewed cup is never pressed again"},
        {"id": "XE1", "name": "xarm_simulator_truth_for_scoring", "active": False, "kind": "sim_read",
         "detail": "simulator cup pose, panel state and fill are recorded only under evaluation_only for scoring; never read by a decision"},
        {"id": "L-STATION", "name": "xarm_station_calibration", "active": False, "kind": "prior",
         "detail": "declared calibration and models: arm bases, table height, camera mounts, machine model and its map pose (aims the first "
                   "look; collision body until the machine is perceived), tray dimensions; listed, not a rule"},
    ]

def station(host, **kwargs):
    """Binding factory for the cafe host: --bind xarm7_bimanual=station=crossbot.robots.xarm.cafe_station:station?{...}"""
    return CafeStation(host, **kwargs)


station.preflight = preflight
