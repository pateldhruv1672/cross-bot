"""CafeG1Body: G1Body for the shared café host (crossbot/agents/team/core/cafe_host.py), on the café's own prims.

Binding string for the host: --bind g1=g1=crossbot.agents.team.core.cafe_bindings:g1?{"body": "crossbot.robots.g1.cafe_body:CafeG1Body"}

What it does
* Uses the G1 that envs/coffee_lab already contains (/World/Robots/g1/robot, docked and pinned by its URDF world joint): no
  second robot. tray_sim.py's construction + control code is loaded in HOSTED mode (its run section is not executed), so
  the G1 runs the same GR00T lower policy, arm IK, Revo2 hand closure, pick/carry/place phase machines as the
  standalone runs. The pin joint is released the same way tray_sim releases it.
* Shared physical identity: the tray and cups are the café prims the xArm station uses (customData crossbot:id 'tray',
  semantic 'cup'); the G1 never creates its own tray or cup. entities() declares them so the host can refuse a clash.
* Geometry gate: G1's tray grasp is validated only for the flat tray (35 mm rim, Revo2 thumb lock). setup() measures the
  café tray prim in its own frame and refuses (no silent re-framing, no substitution) when its rim height, footprint or
  frame convention differ from the grasp's TraySpec.
* Delivery desks: layout deliveries (tray_place, robot_pose) with the real desk prim; desk top from the prim bounds;
  release support = PhysX contact between the tray and that desk prim.
* Payload: at pick time the cups on the tray and their masses are read from the simulator (listed fallback G1-S6);
  fill is unknown (trial profile sim-fill-unverified).
"""
from __future__ import annotations

import math
import time
import os
from pathlib import Path
from typing import Optional

import numpy as np

from crossbot.robots.g1.tray_body import TraySimBody

HERE = Path(__file__).resolve().parent
TRAY_SIM = HERE / "tray_sim.py"
RUN_MARK = "\n# ---------------- run ----------------"
GEOM_TOL_XY, GEOM_TOL_Z = 0.02, 0.006
REQUIRED_PHYSICS_HZ = 200
DEFAULT_ARGV = ["--tray", "flat", "--scenario", "place", "--speed", "0.15", "--variants", "after", "--payload-split", "support",
                "--payload-com", "layout", "--carry-clearance", "0.035", "--release-check", "--release-unload", "servo_tilt",
                "--tilt-step-cap", "0.02", "--tilt-margin", "torso", "--settle-still", "--retreat-dist", "0.30",
                "--release-squat", "0.075", "--cups-visual", "proxy", "--insertion", "staged", "--place-bias-x", "0.014",
                "--seed-list", "0", "--tray-grip", "firm", "--executor-layout", "lab"]


class CafeBodyRefused(RuntimeError):
    """setup() cannot bind the G1 to this café stage; the message names the exact gap (no stand-in)."""


def load_tray_sim_hosted(cfg: dict) -> dict:
    """Execute tray_sim.py up to its run section with HOSTED=cfg; returns the module namespace."""
    src = TRAY_SIM.read_text(encoding="utf-8")
    if RUN_MARK not in src:
        raise CafeBodyRefused("tray_sim.py run-section marker not found")
    head = src.split(RUN_MARK)[0]
    ns = {"__name__": "crossbot_g1_tray_sim_hosted", "__file__": str(TRAY_SIM), "HOSTED": cfg}
    exec(compile(head, str(TRAY_SIM), "exec"), ns)   # noqa: S102  (repo source, same as running tray_sim.py)
    return ns


def _find_tagged(stage, ident=None, semantic=None):
    """Prims whose customData crossbot:id / crossbot:semantic match (nested dictionary, as build_coffee_lab._tag writes)."""
    out = []
    if ident is None and semantic is None:
        return out
    for p in stage.Traverse():
        if (ident is None or p.GetCustomDataByKey("crossbot:id") == ident) and \
                (semantic is None or p.GetCustomDataByKey("crossbot:semantic") == semantic):
            out.append(p)
    return out


def _world_T(prim):
    from pxr import UsdGeom
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
    T = np.array(m, float).T            # Gf row-vector matrix -> column convention
    R = T[:3, :3]
    sc = np.linalg.norm(R, axis=0)
    T[:3, :3] = R / np.where(sc > 0, sc, 1.0)
    return T, sc


def _local_bounds(prim):
    from pxr import Usd, UsdGeom
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    r = bc.ComputeUntransformedBound(prim).ComputeAlignedRange()
    return np.array(r.GetMin(), float), np.array(r.GetMax(), float)


def _world_top(prim) -> float:
    from pxr import Usd, UsdGeom
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    return float(bc.ComputeWorldBound(prim).ComputeAlignedRange().GetMax()[2])


def check_tray_geometry(lo, hi, spec_flat, spec_rim) -> tuple:
    """Measured tray (local bounds of the tagged tray prim) against the G1 grasp's TraySpec convention: x = depth (short
    side, along the robot's forward axis at the grasp), y = long side, z up from the underside at 0, origin centred.
    Returns (spec or None, yaw_offset_deg, reasons). A prim whose long side lies along its own x gets an EXPLICIT +90 deg
    grasp-frame offset (reported, never silent). Every failed condition is listed."""
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))) or np.any(hi < lo) or np.any(np.abs(hi) > 1e6):
        return None, 0.0, ["tray geometry did not resolve (empty bounds: referenced asset missing?)"]
    ext = hi - lo
    centre = (hi[:2] + lo[:2]) / 2
    rim = float(ext[2])
    why, yaw_off = [], 0.0
    fx = abs(ext[0] - spec_flat.depth_x) <= GEOM_TOL_XY and abs(ext[1] - spec_flat.length_y) <= GEOM_TOL_XY
    sw = abs(ext[1] - spec_flat.depth_x) <= GEOM_TOL_XY and abs(ext[0] - spec_flat.length_y) <= GEOM_TOL_XY
    if sw and not fx:
        yaw_off = 90.0
    elif not fx:
        why.append(f"footprint {np.round(ext[:2], 3).tolist()} m does not match the G1 grasp tray {[spec_flat.depth_x, spec_flat.length_y]} m")
    if float(np.linalg.norm(centre)) > GEOM_TOL_XY or abs(float(lo[2])) > GEOM_TOL_Z:
        why.append(f"prim origin is not at the underside centre (local min {np.round(lo, 3).tolist()}, max {np.round(hi, 3).tolist()})")
    spec = None
    if abs(rim - spec_flat.height) <= GEOM_TOL_Z:
        spec = spec_flat
    elif abs(rim - spec_rim.height) <= GEOM_TOL_Z:
        why.append(f"rim is {rim * 1000:.0f} mm (SimReady D00951). The G1 Revo2 thumb-lock grasp is validated only for the "
                   f"{spec_flat.height * 1000:.0f} mm flat tray; on the 64 mm rim the thumb ends on the outer edge (tray.py, dev2-dev19). "
                   "Decision needed: make the shared café tray the flat tray for both xArm and G1, or develop and validate a D00951 grasp")
    else:
        why.append(f"rim {rim * 1000:.0f} mm matches no validated G1 grasp tray")
    return (None if why else spec), yaw_off, why


def _rigid_descendant(stage, prim):
    from pxr import Usd, UsdPhysics
    rb = [q for q in Usd.PrimRange(prim) if q.HasAPI(UsdPhysics.RigidBodyAPI)]
    return rb


def _Rz(deg):
    a = math.radians(deg); T = np.eye(4)
    T[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    return T


class FramedBodyView:
    """Rigid-body view whose reported pose is the body pose composed with a fixed local frame rotation about z (the
    explicit tray grasp-frame offset). Velocities and everything else pass through."""

    def __init__(self, inner, yaw_deg: float):
        self.inner = inner
        h = math.radians(yaw_deg) / 2
        self.q_off = np.array([0.0, 0.0, math.sin(h), math.cos(h)])   # xyzw

    def get_transforms(self):
        raw = self.inner.get_transforms()
        tr = np.array(raw.detach().cpu().numpy() if hasattr(raw, "detach") else (raw.numpy() if hasattr(raw, "numpy") else raw), dtype=np.float64)
        x1, y1, z1, w1 = tr[0, 3:7]; x2, y2, z2, w2 = self.q_off
        tr[0, 3:7] = [w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2]
        return tr

    def __getattr__(self, name):
        return getattr(self.inner, name)


class CafeG1Body(TraySimBody):
    pose_source = "Isaac pelvis root state (odometry stand-in, fallback G1-S3)"

    def __init__(self, host, argv_extra=None, odometry: str = "sim", start_pose=None, imu_seed: int = 21):
        """odometry 'sim' (default, old behaviour): pelvis pose from Isaac (fallback G1-S3). 'leg': pose from the G1's own
        sensors only, joint encoders + pelvis IMU (crossbot.robots.g1.odometry), started at a known map pose (default: the
        g1_dock of the pack's semantic map, fallback L-DOCK); the lower-body policy then gets attitude from the IMU filter and
        angular rate from the gyro. Simulator truth goes only to self.score_log (evaluation after the run)."""
        if odometry not in ("sim", "leg"):
            raise ValueError(f"odometry {odometry!r}")
        self.host = host
        self.argv_extra = list(argv_extra or [])
        self.ns = None; self.e = None; self._job = None
        self._bound = False; self._view = None
        self.refs = {}
        self.cams = []
        self.odometry, self.start_pose, self.imu_seed = odometry, start_pose, int(imu_seed)
        self.odom = None; self.imu = None; self.score_log = []; self._steps = 0; self._last_score_t = -1e9
        if odometry == "leg":
            self.pose_source = "G1 leg-inertial odometry (joint encoders + pelvis IMU), started at the mapped g1_dock pose"
            self.pose_fallback = {"id": "L-DOCK", "where": "g1 leg-inertial odometry initialisation",
                                  "why": "odometry starts at the mapped g1_dock pose (layout prior); afterwards only joint encoders + IMU"}

    # ---------------- construction in the host's stage ----------------
    def setup(self, stage, world, lab_frame) -> None:
        from crossbot.robots.g1 import tray as TR
        hz = int(getattr(self.host, "physics_hz", 0) or 0)
        if hz != REQUIRED_PHYSICS_HZ:
            raise CafeBodyRefused(f"G1 control is tuned at {REQUIRED_PHYSICS_HZ} Hz physics (4 substeps per 50 Hz tick); host runs {hz} Hz")
        robots = _find_tagged(stage, "g1", "robot")
        if len(robots) != 1:
            raise CafeBodyRefused(f"expected one café G1 holder tagged crossbot:id g1 (robot), found {len(robots)}")
        holder = robots[0]; robot = stage.GetPrimAtPath(str(holder.GetPath()) + "/robot")
        if not robot or not robot.IsValid():
            raise CafeBodyRefused(f"no robot prim under {holder.GetPath()}")
        trays = _find_tagged(stage, "tray")
        if len(trays) != 1:
            raise CafeBodyRefused(f"expected exactly one café prim with crossbot:id 'tray', found {len(trays)}")
        tray = trays[0]
        lo, hi = _local_bounds(tray)
        spec, yaw_off, why = check_tray_geometry(lo, hi, TR.FLAT_TRAY, TR.TraySpec())
        rbs = _rigid_descendant(stage, tray)
        if len(rbs) != 1:
            why.append(f"tray prim has {len(rbs)} rigid bodies under it (need exactly one)")
        if why:
            raise CafeBodyRefused("shared tray " + str(tray.GetPath()) + ": " + "; ".join(why))
        self.tray_yaw_off = yaw_off
        cups = _find_tagged(stage, None, "cup")
        desks = {}
        for tb in ("table_a", "table_b", "table_c"):
            ps = _find_tagged(stage, tb, "delivery_table")
            if len(ps) == 1:
                desks[tb] = str(ps[0].GetPath())
        self.refs = {"robot_holder": str(holder.GetPath()), "robot": str(robot.GetPath()), "tray": str(tray.GetPath()), "tray_body": str(rbs[0].GetPath()), "tray_frame_offset_deg": yaw_off,
                     "tray_local_bounds": [np.round(lo, 4).tolist(), np.round(hi, 4).tolist()],
                     "cups": {p.GetCustomDataByKey("crossbot:id"): str(p.GetPath()) for p in cups}, "desks": desks}
        usd = os.environ.get("CROSSBOT_G1_REVO2_USD", "")
        argv = DEFAULT_ARGV + (["--usd", usd] if usd else []) + self.argv_extra
        cfg = {"argv": argv, "app": getattr(self.host, "app", None), "stage": stage, "tray_spec": spec, "build_env": self._build_env}
        self.ns = load_tray_sim_hosted(cfg)
        self.e = self.ns["ENV"][0]
        self.e["ext"] = True; self.e["ext_cmd"] = None
        self._add_head_camera(stage)
        if self.odometry == "leg":
            self._setup_odometry(stage)
        self.host.on_physics(self._on_physics)

    def _setup_odometry(self, stage):
        from crossbot.robots.g1.odometry import G1LegOdometry
        from crossbot.sensors.isaac_rig import attach_imu
        from crossbot.sensors.specs import load_suite
        self.imu = attach_imu(stage, robot_root=self.refs["robot"], sensor=load_suite("g1").sensors["imu_pelvis"], seed=self.imu_seed)
        sp = self.start_pose
        if sp is None:
            import json
            sem = json.loads((Path(__file__).resolve().parents[3] / "envs" / "coffee_lab" / "maps" / "coffee_lab_semantic.json").read_text())
            sp = next(d["pose"] for d in sem["docks"] if d["id"] == "g1_dock")
        self.odom = G1LegOdometry(self.ns["model"])
        self.odom.reset(float(sp[0]), float(sp[1]), math.radians(float(sp[2])), sigma_xy=0.05, sigma_yaw=math.radians(1.0))
        cal = Path(__file__).resolve().parent / "calib" / "imu_pelvis_gyro_bias.json"
        if cal.exists():                                 # stored IMU calibration (own sensor, learned standing still), not sim state
            import json as _json
            b_ = _json.loads(cal.read_text())["gyro_bias_rad_s"]
            self.odom.gyro_bias[:2] = [float(b_[0]), float(b_[1])]
            self.refs["imu_gyro_bias_prior"] = [float(v) for v in b_]
        self.refs["odometry_start"] = [float(v) for v in sp]
        self._imu_last = None
        self.e["state_est"] = lambda: (self.odom.root_xyzw(), self.odom.gyro)

    def _odom_step(self):
        """Every physics step: joint encoders + pelvis IMU -> estimate. Truth is sampled at 2 Hz for scoring only."""
        ns, e = self.ns, self.e
        self._steps += 1
        t_s = self._steps / float(REQUIRED_PHYSICS_HZ)
        q = ns["npy"](e["art"].get_dof_positions())[0]
        imu = self.imu.read(); self._imu_last = imu
        qd = {n: float(q[i]) for n, i in e["dof"].items() if n.endswith("_joint")}
        if self.odom._t is None:
            self.odom.level_from_accel(imu["accel"])
        self.odom.update(t_s, qd, imu["gyro"], imu["accel"])
        if t_s - self._last_score_t >= 0.5:                      # SCORING ONLY: simulator pelvis next to the estimate
            rt = ns["npy"](e["art"].get_root_transforms())[0]
            Rr = ns["quat_xyzw_to_matrix"](rt[3:7])
            lt = ns["npy"](e["art"].get_link_transforms())[0]
            feet = {s_: [round(float(v), 4) for v in lt[e["L"][f"{s_}_ankle_roll_link"], :3]] for s_ in ("left", "right") if f"{s_}_ankle_roll_link" in e["L"]}
            self.score_log.append({"t": round(t_s, 3), "truth": [round(float(rt[0]), 4), round(float(rt[1]), 4), round(float(rt[2]), 4),
                                   round(math.degrees(math.atan2(Rr[1, 0], Rr[0, 0])), 2)], "truth_feet": feet, "est": self.odom.estimate(),
                                   "phase": e.get("phase"), "cmd": list(e.get("ext_cmd") or (0.0, 0.0, 0.0))})
            self._last_score_t = t_s

    def _build_env(self, ns) -> dict:
        """ENV entry from the café prims (called by tray_sim's construction in HOSTED mode)."""
        stage = ns["stage"]
        Th, _ = _world_T(stage.GetPrimAtPath(self.refs["robot_holder"]))
        yaw0 = math.atan2(Th[1, 0], Th[0, 0])
        Tt = _world_T(stage.GetPrimAtPath(self.refs["tray_body"]))[0] @ _Rz(self.refs["tray_frame_offset_deg"])
        dests = {}
        for tb, d in (ns["LAB_DELIV"] or {}).items():
            if tb not in self.refs["desks"]:
                continue
            top = _world_top(stage.GetPrimAtPath(self.refs["desks"][tb]))
            yw = math.radians(d["robot_pose"][2])
            Td = np.eye(4); Td[:3, :3] = [[math.cos(yw), -math.sin(yw), 0], [math.sin(yw), math.cos(yw), 0], [0, 0, 1]]
            Td[:3, 3] = [d["tray_place"][0], d["tray_place"][1], top]
            dests[tb] = {"T_world_tray": Td, "stand_top": top, "robot_pose": d["robot_pose"], "contact_prims": [self.refs["desks"][tb]]}
        dest = dests.get("table_a") or (next(iter(dests.values())) if dests else None)
        return {"k": 0, "variant": "after", "seed": 0, "root": self.refs["robot_holder"], "robot_prim": self.refs["robot"],
                "origin": Th[:3, 3].copy(), "yaw0": yaw0, "rng": np.random.default_rng(1000), "cups": [], "stand": None,
                "tray_path": self.refs["tray_body"], "offset": None, "dest": dest, "dests": dests,
                "payload": (ns["args"].payload_split, ns["args"].payload_com), "pick_top": float(Tt[2, 3]), "tray_spawn_T": Tt}

    def _add_head_camera(self, stage):
        from pxr import Gf, UsdGeom
        link = next((p for p in stage.Traverse() if str(p.GetPath()).startswith(self.refs["robot"]) and p.GetName() == "d435_link"), None)
        if link is None:
            return
        path = str(link.GetPath()) + "/g1_head_cam"
        cam = UsdGeom.Camera.Define(stage, path)
        R_lr = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)      # d435_link x forward -> USD camera -Z
        q = Gf.Matrix3d(*R_lr.T.flatten().tolist()).ExtractRotation().GetQuat()
        xf = UsdGeom.Xformable(cam.GetPrim()); xf.ClearXformOpOrder()
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(q.GetReal(), *q.GetImaginary()))
        cam.GetFocalLengthAttr().Set(1.93); cam.GetHorizontalApertureAttr().Set(3.896); cam.GetVerticalApertureAttr().Set(2.453)
        cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 30.0))
        self.cams = [path]

    def _on_physics(self, dt):
        if not self._bound:
            from isaacsim.core.simulation_manager import SimulationManager
            view = SimulationManager.get_physics_sim_view()
            if view is None:
                return
            self.ns["_init_env_views"](self.e, view)
            if self.refs.get("tray_frame_offset_deg"):
                self.e["tray_v"] = FramedBodyView(self.e["tray_v"], self.refs["tray_frame_offset_deg"])
            self.ns["view"] = view; self._view = view; self._bound = True
        if self.odom is not None:
            self._odom_step()
        self.ns["on_step"](dt)
        if self.ns["S"].get("err"):
            raise RuntimeError("G1 control error: " + self.ns["S"]["err"][-800:])

    # ---------------- G1Body ----------------
    def entities(self) -> dict:
        ents = {"g1": self.refs.get("robot_holder"), "tray": self.refs.get("tray")}
        ents.update({k: v for k, v in (self.refs.get("cups") or {}).items() if k})
        ents.update(self.refs.get("desks") or {})
        return {k: v for k, v in ents.items() if v}

    def cameras(self) -> list:
        return list(self.cams)

    def pose_lab(self):
        if not self._bound:
            return None
        if self.odom is not None:
            if self.odom._t is None:
                return None
            o = self.odom
            return [round(o.x, 4), round(o.y, 4), round(o.z, 4), round(math.degrees(o.yaw), 2)]
        return super().pose_lab()

    def pose_sigma(self) -> Optional[dict]:
        """Own-pose uncertainty (leg odometry only): {"xy_m", "yaw_deg"}; None in simulator-pose mode."""
        if self.odom is None or self.odom._t is None:
            return None
        return {"xy_m": round(math.sqrt(self.odom.var_xy), 4), "yaw_deg": round(math.degrees(math.sqrt(self.odom.var_yaw)), 3)}

    def pose_estimate(self) -> Optional[dict]:
        """Own pose estimate summary for ready.json (composeReal0530 E5): {sigma_xy_m, sigma_yaw_deg, source, t}; None in
        simulator-pose mode (then ready.json says why)."""
        if self.odom is None or self.odom._t is None:
            return None
        e = self.odom.estimate()
        return {"sigma_xy_m": e["sigma_xy_m"], "sigma_yaw_deg": e["sigma_yaw_deg"], "source": e["source"], "t": round(float(self.odom._t), 4),
                "t_clock": "simulation time of the last odometry update"}

    def fallen(self) -> bool:
        if self.odom is not None and self.odom._t is not None:          # own sensors: leg-kinematic height and IMU tilt
            if self.odom.height_kin < 0.40 or self.odom.R_wb()[2, 2] < 0.5:
                return True
        return super().fallen()

    def begin_pick(self, target: str) -> None:
        """Refresh the pre-grasp references from the café as it is now (xArm may have placed a cup), then hand over."""
        if not self._bound:
            self._job = {"kind": "pick", "refused": "physics views not bound yet"}
            return
        ns, e, stage = self.ns, self.e, self.ns["stage"]
        pose, TR = ns["pose"], ns["TR"]
        Tt = pose(e["tray_v"])
        Ti = np.linalg.inv(Tt)
        spec = ns["TRAY"]
        on, items = [], [(spec.mass, (0.0, 0.0, spec.bottom / 2))]
        from pxr import UsdPhysics
        for cid, holder_path in (self.refs.get("cups") or {}).items():
            rbs = _rigid_descendant(stage, stage.GetPrimAtPath(holder_path))     # café cups: the body is a descendant of the holder
            if len(rbs) != 1:
                continue
            path = str(rbs[0].GetPath())
            v = self._view.create_rigid_body_view(path)
            rel = (Ti @ pose(v))[:3, 3]
            if abs(rel[0]) < spec.depth_x / 2 and abs(rel[1]) < spec.length_y / 2 and -0.01 < rel[2] < 0.15:
                ma = UsdPhysics.MassAPI(stage.GetPrimAtPath(path))
                m = float(ma.GetMassAttr().Get() or 0.0) if ma else 0.0
                cspec = TR.MUG
                on.append({"path": path, "id": cid, "spec": cspec, "spawn_in_tray": [float(x) for x in rel], "mass_sim": m, "view": v})
                items.append((m if m > 0 else cspec.mass, (float(rel[0]), float(rel[1]), spec.bottom + cspec.com_height)))
        e["cups"] = [{"path": c["path"], "spec": c["spec"], "spawn_in_tray": c["spawn_in_tray"]} for c in on]
        e["cup_v"] = [c["view"] for c in on]
        e["tray_spawn_T"] = Tt
        e["pick_top"] = float(Tt[2, 3])
        if e.get("scene_invalid"):                       # pre-pick changes (xArm placing the cup) are not pick failures
            e["pre_pick_scene_change"] = e.pop("scene_invalid")
        perc = e.get("tray_world_perc")
        if perc is not None:
            # own perception: tray pose and cups from the head camera (station driver). Cup views above stay for scoring only.
            e["tray_spawn_T"] = np.asarray(perc, float); e["pick_top"] = float(perc[2, 3])
            pc = [c for c in (e.get("perc_cups") or []) if c.get("on_tray")]
            items = [(spec.mass, (0.0, 0.0, spec.bottom / 2))] + [
                (TR.MUG.mass, (float(c["centroid_tray"][0]), float(c["centroid_tray"][1]), spec.bottom + TR.MUG.com_height)) for c in pc]
        mass, com = TR.payload_from_items(items)
        ns["PAYLOAD"] = float(mass); ns["COM_BY_SOURCE"]["layout"] = com; ns["LAYOUT_COM"] = com
        self.payload_note = {"source": "head camera (cups) + pack prior mass" if perc is not None else "simulator state",
                             "cups_perceived_on_tray": None if perc is None else len(pc),
                             "cups_on_tray_scoring_only": [c["id"] for c in on], "cup_masses_sim_scoring_only": [c["mass_sim"] for c in on],
                             "payload_kg": round(float(mass), 3), "com_m": np.round(np.asarray(com, float), 4).tolist()}
        super().begin_pick(target)

    def pick_step(self, sim_t: float):
        out = super().pick_step(sim_t)
        if out is not None and self.refs.get("tray_frame_offset_deg"):
            out.setdefault("measured", {})["tray_frame_offset_deg"] = self.refs["tray_frame_offset_deg"]
        if out is not None and self.e.get("tray_world_perc") is not None:
            out.setdefault("priors", []).append({"id": "P-cup-mass", "where": "pick: payload model",
                "why": f"cup count from the head camera, mass per cup from the pack prior ({self.ns['TR'].MUG.mass} kg); fill unknown"})
        elif out is not None:
            out.setdefault("fallbacks", []).append({"id": "G1-S6", "where": "pick: payload model",
                "why": "cups on the tray and their masses read from simulator state; fill unknown (sim-fill-unverified)"})
            out.setdefault("measured", {})["payload"] = getattr(self, "payload_note", None)
        return out

    def stop(self) -> None:
        if self.e is not None:
            super().stop()


class CafeG1BodyR6(CafeG1Body):
    """The G1 path validated on the Spark in cafe_start_r6 (commit 3d62f36, station_pickup.py flags
    --policy-attitude ahrs --spawn-arms --still-bias [--walk-arms bench]), as a host factory for the café host.
    CafeG1Body (Isaac root pose, binding inside the physics-step callback) stays as the labelled baseline.

    Differences from CafeG1Body:
    - pose from the G1's own sensors only: leg-inertial odometry (joint encoders + pelvis IMU) started at the mapped g1_dock;
      the lower-body policy reads attitude from attitude_filter.MahonyAHRS v2 (IMU only), yaw from the odometry;
    - setup action: arms and joint targets bound at the authored spawn pose (café: 0 rad = GR00T bench hold), no teleport;
    - the articulation is bound from the app-update event stream, never inside the PhysX step callback (cafe_start_r4/r5:
      binding inside the step made PhysX report spurious body rates and the run died at 0.04 s); control still runs per physics step;
    - strict stillness detector, yaw gyro bias only (crossbot.robots.g1.start_sequence.StillYawBias), once per app update;
    - optional bench arm hold (arms 0 rad, hands open) while walking empty-handed.
    Not yet run inside the café host in Isaac: validated pieces are the station_pickup.py runs (r6); this wrapper only moves them.
    Rim-pinch pickup uses the same hosted tray_sim machinery as station_pickup (--grip rim); the cuRobo arm planner is not wired."""

    def __init__(self, host, policy_attitude: str = "ahrs", spawn_arms: bool = True, still_bias: bool = True,
                 walk_arms: str = "bench", grip: str = "rim", imu_log: str = None, start_pose=None, imu_seed: int = 21,
                 top_camera: bool = False):
        if policy_attitude not in ("ahrs", "odom"):
            raise ValueError(f"policy_attitude {policy_attitude!r}")
        if walk_arms not in ("bench", "tucked", None, ""):
            raise ValueError(f"walk_arms {walk_arms!r}")
        argv = ["--grip", grip, "--rim-up", "0.04", "--carry-clearance", "0.03"] + (["--init-arms", "spawn"] if spawn_arms else [])
        super().__init__(host, argv_extra=argv, odometry="leg", start_pose=start_pose, imu_seed=imu_seed)
        self.r6 = {"policy_attitude": policy_attitude, "spawn_arms": bool(spawn_arms), "still_bias": bool(still_bias),
                   "walk_arms": walk_arms or "tucked", "grip": grip, "imu_log": imu_log}
        self.start_log = []
        self._app_sub = None
        self._att_wrapped = False; self._bench_set = False
        from crossbot.robots.g1.start_sequence import StillYawBias
        self._still = StillYawBias() if still_bias else None
        self.setup_actions = (["arms bound at the authored spawn pose (0 rad, bench hold): no teleport at bind"] if spawn_arms else [])
        # ADDED sensor (Dhruv 2026-11-28 02:22, cross-bot/state/parallelRun/g1TopCamera): RGB-D on top of the head + the stock
        # MID-360 published as timestamped observations (crossbot/robots/g1/top_camera.py). Off unless the run asks for it.
        self.top_cam_on = bool(top_camera)
        self._top, self._top_n, self._top_next_t, self._top_lidar_last = None, 0, 0.0, None
        self._top_rgb = self._top_depth = self._top_lidar = None
        if self.top_cam_on:
            self.setup_actions.append("ADDED sensor g1_top_cam (RGB-D on top of the head, simulation only) + MID-360 observations")

    def setup(self, stage, world, lab_frame) -> None:
        super().setup(stage, world, lab_frame)
        self.e["ext_motion_gate"] = self._hold_gate     # G1-L1: loaded motion not certified (see cafe_controller)
        if self.top_cam_on:
            self._add_top_camera(stage)
        import omni.kit.app
        self._app_sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(self._on_app_update, name="crossbot_g1_r6")

    def _log(self, kind, **kw):
        self.start_log.append({"kind": kind, "sim_t": round(float(getattr(self.host, "sim_t", 0.0)), 3), **kw})

    def _on_physics(self, dt):
        if not self._bound:
            return                                   # bound from the app-update stream, outside the PhysX step (r4/r5)
        super()._on_physics(dt)

    def _on_app_update(self, _ev=None):
        try:
            t = float(getattr(self.host, "sim_t", 0.0))
            if not self._bound:
                from isaacsim.core.simulation_manager import SimulationManager
                view = SimulationManager.get_physics_sim_view()
                if view is None:
                    return
                self.ns["_init_env_views"](self.e, view)
                if self.refs.get("tray_frame_offset_deg"):
                    self.e["tray_v"] = FramedBodyView(self.e["tray_v"], self.refs["tray_frame_offset_deg"])
                self.ns["view"] = view; self._view = view; self._bound = True
                self._log("bound", where="app-update event stream (outside the PhysX step)", physics_step=self._steps)
                return
            od = self.odom
            if od is None or self.e.get("state_est") is None:
                return
            if not self._att_wrapped:
                self._att_wrapped = True
                if self.r6["imu_log"] and getattr(od, "imu_log", None) is None:
                    od.imu_log = open(self.r6["imu_log"], "w", buffering=1 << 16)
                if self.r6["policy_attitude"] == "ahrs":
                    from crossbot.robots.g1.start_sequence import wrap_policy_attitude_ahrs
                    self._log("policy_attitude_ahrs", **wrap_policy_attitude_ahrs(self.e, od))
            if self.r6["walk_arms"] == "bench" and not self._bench_set and self.e.get("ctrl") is not None and not self._carrying():
                self._bench_set = True
                from crossbot.robots.g1.start_sequence import set_bench_arms
                set_bench_arms(self.e["ctrl"])
                self._log("walk_arms_set", posture="bench GR00T default hold (arms 0 rad, hands open)", label="setup action at the dock")
            if self._still is not None:
                rec = self._still.update(t, od, self.e.get("ext_cmd"))
                if rec and (rec["first"] or len(self._still.records) % 10 == 0):
                    self._log("still_bias", **rec)
            if self.top_cam_on and od._t is not None:
                self._capture_top(t)
        except Exception as ex:
            self._log("r6_app_update_error", error=f"{type(ex).__name__}: {ex}")

    # ---------------- ADDED top camera + MID-360 observations (no decisions here) ----------------
    def _add_top_camera(self, stage) -> None:
        from pxr import Gf, UsdGeom
        from crossbot.robots.g1 import top_camera as TC
        sp = TC.TOP_CAM
        link = next((p for p in stage.Traverse() if str(p.GetPath()).startswith(self.refs["robot"]) and p.GetName() == sp["parent_link"]), None)
        if link is None:
            raise CafeBodyRefused(f"no {sp['parent_link']} under the G1 for the added top camera")
        path = str(link.GetPath()) + "/" + sp["name"]
        cam = UsdGeom.Camera.Define(stage, path)
        T = TC.T_parent_usdcam(sp)
        xf = UsdGeom.Xformable(cam.GetPrim()); xf.ClearXformOpOrder()
        xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Matrix4d(*T.T.flatten().tolist()))
        ap = 20.955
        cam.GetHorizontalApertureAttr().Set(ap); cam.GetVerticalApertureAttr().Set(ap * sp["height"] / sp["width"])
        cam.GetFocalLengthAttr().Set(ap / (2.0 * math.tan(math.radians(sp["hfov_deg"]) / 2.0)))
        cam.GetClippingRangeAttr().Set(Gf.Vec2f(*[float(v) for v in sp["clip_m"]]))
        import omni.replicator.core as rep
        rp = rep.create.render_product(path, (sp["width"], sp["height"]))
        self._top_rgb = rep.AnnotatorRegistry.get_annotator("rgb"); self._top_rgb.attach([rp])
        self._top_depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"); self._top_depth.attach([rp])
        from crossbot.sensors.isaac_rig import attach_lidar
        from crossbot.sensors.specs import load_suite
        self._top_lidar = attach_lidar(stage, self.refs["robot"], load_suite("g1").sensors["mid360"], name="rtx_lidar_obs")
        self.refs["top_cam"] = {"path": path, "added": True, "label": sp["label"], "lidar": self._top_lidar.path,
                                "lidar_mount_check": self._top_lidar.mount_check}
        # same-frame semantics through the team perception path (SAM 3 server), off the physics thread
        from crossbot.robots.g1.top_perception import PerceptionWorker
        import json as _json
        try:
            sem = _json.loads((Path(__file__).resolve().parents[3] / "envs" / "coffee_lab" / "maps" / "coffee_lab_semantic.json").read_text())
            hint = {t_["id"]: t_["centre"][:2] for t_ in sem.get("delivery_tables", [])}
        except Exception:  # noqa: BLE001
            hint = None
        self._map_tables_world = hint
        self._top_perc = PerceptionWorker(self._make_segmenter, map_tables=hint)   # layout ids = labelled hints only

    @staticmethod
    def _make_segmenter():
        from crossbot.perception.sam3_client import Sam3Client
        return Sam3Client(port=int(os.environ.get("CROSSBOT_G1_SAM3_PORT", "18741")), timeout_s=5.0, connect_timeout_s=5.0,
                          host=os.environ.get("CROSSBOT_G1_SAM3_HOST", "127.0.0.1"))

    def _capture_top(self, t: float) -> None:
        """One observation frame every 1/rate s: RGB and depth from the same render product (same render step), the newest
        MID-360 scan, and the robot's OWN pose estimate and joint encoders for the camera pose. Never simulator truth."""
        from crossbot.robots.g1 import top_camera as TC
        for sc in self._top_lidar.fetch() if self._top_lidar is not None else []:
            self._top_lidar_last = (float(t), np.asarray(sc.xyz, float))
        if t < self._top_next_t:
            return
        rgb, dep = self._top_rgb.get_data(), self._top_depth.get_data()
        if rgb is None or dep is None or not getattr(rgb, "size", 0) or not getattr(dep, "size", 0):
            return
        self._top_next_t = t + 1.0 / float(TC.TOP_CAM["rate_hz"]); self._top_n += 1
        e_, od, m = self.e, self.odom, self.ns["model"]
        qn = self.ns["npy"](e_["art"].get_dof_positions())[0]
        wq = {n: float(qn[e_["dof"][n]]) for n in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint") if n in e_["dof"]}
        c, s = math.cos(od.yaw), math.sin(od.yaw)
        T_bp = np.eye(4); T_bp[:3, :3] = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]) @ od.R_wb()   # base = yaw-only frame
        T_bc = T_bp @ m.transform("pelvis", TC.TOP_CAM["parent_link"], wq) @ TC.T_parent_optical()
        lid = None
        if self._top_lidar_last is not None:
            tl, xyz = self._top_lidar_last
            T_bl = T_bp @ m.transform("pelvis", "mid360_link", wq)
            xyz = xyz[np.isfinite(xyz).all(1) & (np.linalg.norm(xyz, axis=1) > 0.10)]
            lid = {"frame_id": f"mid360@{tl:.3f}", "t_sim": round(tl, 4), "xyz_base": (T_bl[:3, :3] @ xyz.T).T + T_bl[:3, 3], "T_base_lidar": T_bl}
        from crossbot.robots.g1.ego_motion import self_segments
        qall = {n: float(qn[i]) for n, i in e_["dof"].items()}
        segs = self_segments(m, qall, T_bp, float(od.z))
        est = od.estimate(); fid = f"top_{self._top_n:06d}"
        self._top = {"frame_id": fid, "rgb_frame_id": fid, "t_sim": round(float(t), 4), "t_wall": time.time(),
                     "rgb": np.asarray(rgb)[..., :3].astype(np.uint8).copy(), "depth": np.squeeze(np.asarray(dep, np.float32)).copy(),
                     "K": TC.intrinsics(), "T_base_cam": T_bc, "base_height_m": float(od.z), "lidar": lid, "self_segments_base": segs,
                     "pose_est": {"x": est["x"], "y": est["y"], "yaw_deg": est["yaw_deg"], "sigma_xy_m": est["sigma_xy_m"],
                                  "sigma_yaw_deg": est["sigma_yaw_deg"], "t_sim": round(float(od._t), 4), "source": est["source"]}}
        self._top_ring = (getattr(self, "_top_ring", None) or []) + [self._top]
        del self._top_ring[:-20]                                   # recent frames, so perception and coverage cite exact frames
        if getattr(self, "_top_perc", None) is not None:
            self._top_perc.submit(self._top)

    def top_view_frame_ids(self):
        """Ids of the frames still in the recent ring (oldest first), so the publisher can store every captured frame."""
        return [f["frame_id"] for f in (getattr(self, "_top_ring", None) or [])]

    def top_view_frame(self, frame_id=None):
        """Latest top-camera frame (arrays + metadata), or the held frame with that id; None when absent or not enabled."""
        if not self.top_cam_on:
            return None
        if frame_id is None:
            return self._top
        return next((f for f in reversed(getattr(self, "_top_ring", None) or []) if f["frame_id"] == frame_id), None)

    def top_perception(self, frame_id):
        p = getattr(self, "_top_perc", None)
        return None if p is None else p.result(frame_id)

    def top_perception_completed(self) -> list:
        p = getattr(self, "_top_perc", None)
        return [] if p is None else p.completed()

    def top_segmenter_provenance(self):
        """The top-camera segmenter's provenance (SAM 3 server, key_source; no key value), or None without a perception worker."""
        p = getattr(self, "_top_perc", None)
        return None if p is None else p.segmenter_provenance()

    def _carrying(self) -> bool:
        return self._job is not None                  # bench hold is a setup action at the dock, before any pick/carry job

    # ---------------- G1-L1 hold (loaded motion not certified) ----------------
    PLACE_PHASES = ("carry", "p_settle", "p_squat", "p_lower", "p_out", "p_release", "p_unload", "p_retreat", "p_stand",
                    "rp_lower", "rp_open", "rp_up", "rp_retract")

    def latch_hold(self, why: str) -> None:
        """Called by the controller after a successful pick: from now on the tray stays where it is."""
        if getattr(self, "hold_latch", None) is None:
            self.hold_latch = {"since_sim_t": round(float(getattr(self.host, "sim_t", 0.0)), 3), "why": why, "blocked": []}

    def _hold_gate(self, e, t, cmd):
        """Every physics step, before the whole-body controller (tray_sim hook). While the tray is held (phase ext_hold) any
        base command is replaced by zero; any placement, lowering or release phase (the only paths that can open the hands
        with a tray in them) is held with the upper-body targets frozen from before that step. Pick (approach, grasp, lift)
        is untouched. Returns (BaseCommand, freeze_upper_body)."""
        ph = e.get("phase")
        place = ph in self.PLACE_PHASES
        loaded = place or ph == "ext_hold"
        if not loaded:
            return cmd, False
        moving = abs(float(cmd.vx)) > 1e-9 or abs(float(cmd.vy)) > 1e-9 or abs(float(cmd.wz)) > 1e-9
        if moving or place:
            self.latch_hold("loaded motion not certified: swept volume not observable with onboard sensors")
            rec = self.hold_latch["blocked"]
            if not rec or rec[-1]["phase"] != ph:
                rec.append({"sim_t": round(float(t), 3), "phase": ph, "cmd": [round(float(cmd.vx), 3), round(float(cmd.vy), 3), round(float(cmd.wz), 3)]})
            cmd = type(cmd)(0.0, 0.0, 0.0, getattr(cmd, "height", None), getattr(cmd, "torso_rpy", None))
        return cmd, place

    def place_step(self, sim_t: float):
        if self._job is not None and self._job.get("kind") == "place" and getattr(self, "hold_latch", None) is not None:
            self._job = None
            return {"ok": False, "reason": "G1-L1 hold: " + self.hold_latch["why"], "measured": {"hold": self.hold_latch}, "fallbacks": []}
        return super().place_step(sim_t)

    def stillness(self) -> dict:
        s = self._still
        return {"detector": "strict, yaw gyro bias only", "first_still_t": None if s is None else s.still_t0,
                "n_windows": 0 if s is None else len(s.records), "bias": None if self.odom is None else [round(float(v), 5) for v in self.odom.gyro_bias]}

    def stop(self) -> None:
        try:
            if self._app_sub is not None:
                self._app_sub.unsubscribe(); self._app_sub = None
            od = self.odom
            if od is not None and getattr(od, "imu_log", None) is not None:
                od.imu_log.close(); od.imu_log = None
        finally:
            super().stop()


def preflight_stage(usd_path: str) -> Optional[str]:
    """Kit-free check on the built café USD (pxr only): one G1 holder, one tray prim, desks, and the tray geometry gate.
    Returns None when the G1 can bind, else the exact reason."""
    from pxr import Usd
    from crossbot.robots.g1 import tray as TR
    st = Usd.Stage.Open(str(usd_path))
    if st is None:
        return f"cannot open {usd_path}"
    if len(_find_tagged(st, "g1", "robot")) != 1:
        return "café stage has no single G1 holder tagged crossbot:id g1"
    trays = _find_tagged(st, "tray")
    if len(trays) != 1:
        return f"café stage has {len(trays)} prims tagged crossbot:id tray"
    lo, hi = _local_bounds(trays[0])
    _, _, why = check_tray_geometry(lo, hi, TR.FLAT_TRAY, TR.TraySpec())
    if len(_rigid_descendant(st, trays[0])) != 1:
        why.append("tray prim needs exactly one rigid body under it")
    if why:
        return "shared tray: " + "; ".join(why)
    missing = [t for t in ("table_a", "table_b") if len(_find_tagged(st, t, "delivery_table")) != 1]
    return f"delivery desks missing: {missing}" if missing else None
