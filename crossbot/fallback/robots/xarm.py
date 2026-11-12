"""Fallback API for the bimanual xArm-7 cell (resume xarm7_bimanual).

Targets come from the cell's own D435i cameras (two wrist, one bird-eye) through perception (SAM 3 mask + aligned depth ->
centroid, covariance, extent). Motion comes from the cuRobo planner with a collision world rebuilt from the latest depth
frames (crossbot.fallback.curobo_depth: cuRobo Mapper TSDF -> ESDF, both arms self-filtered) plus the other arm's
spheres at its measured joints. Every trajectory is checked (limits, speed, start state, depth-world verdict) and
dry-run against the ESDF before it is sent to the ActuatorGate. Before the final approach the target is perceived again
and the plan is redone if it moved more than `replan_tol_m`.

Planner client: any object with call(op, **kw) -> dict speaking the depth ops (crossbot.datagen.planner_client.Planner
connected to `python -m crossbot.fallback.curobo_depth`). Observation: ctx.observe_full() -> {'joints': {'left': [7],
'right': [7]}, 'gripper': {'left': 0..1, 'right': 0..1}, 'frames': [{'sensor','stamp','depth_m','K','T_world_optical'}]}.
Gripper values are normalized (0 open, 1 closed) as in crossbot.hal.contract.

Measured-state rules (review of #53, 2026-11-12): depth frames need a capture stamp in ctx.sensor_clock that is fresh
against ctx.now() (same max-age rule as perception); the planner must answer with the world built from exactly those
frames, and plans and dry runs must name that world. The dry run covers the arm's side, the other arm at its measured
joints and the attached held box. Geometry is never invented: no default extents for carving or attachment, no held box
at the origin, and a press direction needs a measured face normal with a calibrated covariance.
"""
from __future__ import annotations
import math, uuid
from typing import Any, Dict, List, Optional

import numpy as np

from ..api import ARMS, PrimitiveFailed, RobotAPI, distance, offset, primitive
from ..perception import perceive
from ..safety import check_collision_verdict, check_trajectory, world_problem

TOP_DOWN = [0.0, 1.0, 0.0, 0.0]          # tool z pointing down (w, x, y, z), as the datagen top-down grasps
SENSORS = ["bird_eye", "left_wrist", "right_wrist"]


def _limits():
    from crossbot.hal.contract import XARM7_LIMITS_RAD, XARM7_MAX_VEL_RAD_S
    return np.asarray(XARM7_LIMITS_RAD, float), float(XARM7_MAX_VEL_RAD_S)


class XArmCellAPI(RobotAPI):
    robot_label = "bimanual xArm-7 cell (left and right arm, parallel grippers, 3 RealSense D435i)"
    skills = {
        "pick": "pick up the {object} with {arm}",
        "place": "put the {object} held by {arm} on the {target}",
        "handover": "move the {object} from the table to the {target} with {arm}",
        "press": "press the {button} with {arm}",
        "move_arm_to": "move {arm} above the {target}",
    }
    # Runtime -> fallback parameter contract (catalog: pick {object}, place {object, target}, press {device},
    # move_arm_to {target}, handover {object, robot}). The catalog never names an arm: `arm` is optional; when omitted the
    # instruction leaves the choice to the program and verification checks the arm that actually acted.
    _ARM = {"keys": ("arm",), "required": False, "kind": "arm"}
    param_contract = {
        "pick": {"object": {"keys": ("object",), "required": True}, "arm": _ARM},
        "place": {"object": {"keys": ("object",), "required": True}, "target": {"keys": ("target",), "required": True}, "arm": _ARM},
        "press": {"button": {"keys": ("button", "device"), "required": True}, "arm": _ARM},       # catalog press {device}
        "move_arm_to": {"target": {"keys": ("target",), "required": True}, "arm": _ARM},
        # API-native form only: move a measured object onto a measured place. NOT the catalog handover.
        "handover": {"object": {"keys": ("object",), "required": True}, "target": {"keys": ("target",), "required": True}, "arm": _ARM},
    }
    declined_inputs = {"handover": {"robot": (
        "catalog handover(object, robot) passes the object to another robot's gripper (effect held_by(object, robot)); this "
        "fallback only moves an object onto a measured place and has no receiver-grasp check, so it is not mapped")}}
    ARM_CHOICE = {"pick": "either arm (choose the one that reaches it)", "press": "either arm (choose the one that reaches it)",
                  "move_arm_to": "either arm (choose the one that reaches it)", "place": "the arm that holds it",
                  "handover": "either arm (choose the one that reaches it)"}

    def instruction_fields(self, skill, params):
        f = dict(params)
        f["arm"] = f"the {params['arm']} arm" if params.get("arm") else self.ARM_CHOICE[skill]
        return f

    def verification_problem(self, skill, params):
        if skill in ("pick", "place", "handover", "move_arm_to") and not callable(getattr(self.ctx, "perceive", None)):
            return "the adapter provides no perception service for a fresh after-check"
        if skill == "press" and not callable(getattr(self.ctx, "check_effect", None)):
            return "no measured press effect from the adapter (ctx.check_effect: machine state / button travel)"
        return None

    def __init__(self, ctx, planner, vel_scale: float = 0.5, approach_m: float = 0.10, grasp_depth_m: float = 0.03,
                 replan_tol_m: float = 0.01, max_sigma_m: float = 0.015, max_age_s: float = 2.0,
                 max_normal_sigma: float = 0.05, **kw):
        super().__init__(ctx, **kw)
        self.planner, self.vel_scale = planner, vel_scale
        self.approach_m, self.grasp_depth_m, self.replan_tol_m = approach_m, grasp_depth_m, replan_tol_m
        self.max_sigma_m, self.max_age_s, self.max_normal_sigma = max_sigma_m, max_age_s, max_normal_sigma
        self.limits, self.max_vel = _limits()
        self.holding: Dict[str, Optional[Dict[str, Any]]] = {a: None for a in ARMS}
        self.world: Optional[Dict[str, Any]] = None

    def examples(self) -> str:
        return """objects = ['red mug', 'tray', 'handover spot']
# pick up the red mug with the right arm
mug = detect('red mug')
say(f"mug at {mug['pos']}, sigma {mug['sigma']}")
grasp('right', 'red mug')
objects = ['white cup', 'tray', 'handover spot']
# put the white cup held by the right arm on the tray
place('right', 'white cup', 'tray')
objects = ['white cup', 'tray']
# move the white cup from the table to the tray with the right arm
grasp('right', 'white cup')
place('right', 'white cup', 'tray')
objects = ['espresso machine', 'brew button']
# press the brew button with the left arm
press('left', 'brew button')"""

    # ---------------------------------------------------------------- helpers
    def _obs(self):
        o = self.ctx.observe_full()
        if not o or "joints" not in o:
            raise PrimitiveFailed("observe", "observe_full() returned no joint state")
        return o

    def _arm(self, prim, arm):
        if arm not in ARMS:
            raise PrimitiveFailed(prim, f"arm must be 'left' or 'right', got {arm!r}")
        return arm

    def _other(self, arm):
        return "right" if arm == "left" else "left"

    def _sensor_now(self, prim) -> float:
        """The sensor-domain clock (ctx.now) and its declared identity (ctx.sensor_clock); without both, freshness of
        depth frames and of the collision world cannot be established."""
        if not getattr(self.ctx, "sensor_clock", None):
            raise PrimitiveFailed(prim, "context declares no sensor clock; cannot establish depth-frame freshness")
        now = self.ctx.now() if callable(getattr(self.ctx, "now", None)) else None
        try:
            now = float(now)
        except (TypeError, ValueError):
            now = float("nan")
        if not math.isfinite(now):
            raise PrimitiveFailed(prim, "no finite sensor-domain clock; cannot establish depth-frame freshness")
        return now

    def _fresh_frames(self, prim, o) -> List[Dict[str, Any]]:
        now, clock = self._sensor_now(prim), self.ctx.sensor_clock
        frames, why = [], []
        for f in o.get("frames", []):
            if f.get("depth_m") is None:
                continue
            try:
                st = float(f["stamp"])
            except (KeyError, TypeError, ValueError):
                why.append(f"{f.get('sensor')}: no capture stamp"); continue
            if not math.isfinite(st) or st > now + 0.1:
                why.append(f"{f.get('sensor')}: invalid or future stamp"); continue
            if f.get("clock") != clock:
                why.append(f"{f.get('sensor')}: capture clock {f.get('clock')!r} != sensor clock {clock!r}"); continue
            if now - st > self.max_age_s:
                why.append(f"{f.get('sensor')}: {now - st:.2f} s old (> {self.max_age_s} s)"); continue
            frames.append(f)
        if not frames:
            raise PrimitiveFailed(prim, "no fresh depth frames to build the collision world" + (f" ({'; '.join(why[:4])})" if why else ""))
        if why:                                         # a mixed set: never integrate stale or foreign-clock depth
            raise PrimitiveFailed(prim, "refusing a collision world with stale or unstamped depth frames: " + "; ".join(why[:4]))
        return frames

    def _refresh_world(self, prim, carve: List[Dict[str, Any]]):
        o = self._obs()
        frames = self._fresh_frames(prim, o)
        wid = f"dw_{prim}_{uuid.uuid4().hex[:10]}"
        w = self.planner.call("depth_update", frames=frames, joints={a: list(o["joints"][a]) for a in ARMS}, carve=carve, world_id=wid)
        if w.get("error") or not w.get("id"):
            raise PrimitiveFailed(prim, f"depth world update failed: {w.get('error') or w}")
        bad = world_problem(w, wid, self._sensor_now(prim), self.max_age_s)
        if not bad and w.get("n_frames") != len(frames):
            bad = f"depth world integrated {w.get('n_frames')} frames, {len(frames)} sent"
        if not bad and abs(float(w["stamp"]) - max(float(f["stamp"]) for f in frames)) > 1e-6:
            bad = "depth world stamp does not match the newest frame sent"
        if bad:
            self.world = None
            raise PrimitiveFailed(prim, f"depth world refused: {bad}")
        self.world = w
        self.evidence.append(w["id"])
        return o

    def _world_check(self, prim, w):
        """A plan/dry-run world must be the one this primitive built, still fresh now."""
        if not self.world:
            return "no current depth world"
        return world_problem(w, self.world["id"], self._sensor_now(prim), self.max_age_s)

    def _carve_boxes(self, prim, target: Optional[Dict[str, Any]], margin=0.015):
        """Carve only MEASURED object extents: the target where it was perceived, and each held object where it is NOW
        (tool-relative pose from grasp at the current measured joints, as _attach). An object without a measured 3-D
        extent is refused: carving an invented box could delete a real obstacle from the collision world."""
        boxes = []
        items = []
        if target:
            ext = _extent(target)
            if ext is None:
                raise PrimitiveFailed(prim, f"{target.get('concept') or 'object'} has no measured 3-D extent; refusing to carve an assumed box")
            items.append((target["pos"], ext))
        held = [a for a in ARMS if self.holding.get(a)]
        if held:
            joints = self._obs()["joints"]
            for a in held:
                box = self._attach(prim, a, joints[a])["box"]
                items.append((box["pos"], box["dims"]))
        for c, ext in items:
            boxes.append({"min": [c[i] - ext[i] / 2 - margin for i in range(3)], "max": [c[i] + ext[i] / 2 + margin for i in range(3)]})
        return boxes

    def _plan_execute(self, prim, arm, goal, o, line=False, carry=False, gripper=None):
        """carry=True: the arm holds an object; it is attached at THIS plan's start joints (see _attach)."""
        q0 = list(o["joints"][arm]); oq = list(o["joints"][self._other(arm)])
        attach = self._attach(prim, arm, q0) if carry else None
        op = "depth_plan_line" if line else "depth_plan_pose"
        kw = {"waypoints": [goal]} if line else {"goal": goal}
        plan = self.planner.call(op, side=arm, q_start=q0, other_q=oq, attach=attach, **kw)
        if plan.get("error"):
            raise PrimitiveFailed(prim, f"planner error: {plan['error']}")
        if not plan.get("success"):
            raise PrimitiveFailed(prim, f"no collision-free plan to {np.round(goal['pos'], 3).tolist()} ({plan.get('status')})")
        wid = (self.world or {}).get("id")
        bad = (check_collision_verdict(plan, wid, self._sensor_now(prim), self.max_age_s) if wid else "no current depth world") \
            or check_trajectory(plan.get("traj"), self.limits, self.max_vel, q0, max_vel_scale=1.0)
        if bad:
            raise PrimitiveFailed(prim, f"trajectory refused: {bad}")
        dry = self.planner.call("depth_check", side=arm, q=plan["traj"]["q"], other_q=oq, attach=attach)
        if dry.get("error") or dry.get("collision") is not False:
            raise PrimitiveFailed(prim, f"dry run against the depth world failed: {dry.get('error') or dry.get('max_penetration_cost_m', dry.get('collision'))}")
        scope = dry.get("scope") or {}
        if scope.get("side") != arm or scope.get("other_arm") is not True or scope.get("attached") is not bool(attach):
            raise PrimitiveFailed(prim, f"dry run did not cover this arm, the other arm and the held object: scope {scope}")
        wbad = self._world_check(prim, dry.get("world"))
        if wbad:
            raise PrimitiveFailed(prim, f"dry run used another collision world: {wbad}")
        step = {"action": "follow_trajectory", "target": arm, "args": {"arm": arm, "dt": plan["traj"]["dt"] / self.vel_scale,
                "q": plan["traj"]["q"], "world_id": plan["world"]["id"], "planner": op, "gripper": gripper}}
        res = self._execute(prim, step)
        self.trace.append({"kind": "motion", "arm": arm, "op": op, "n": len(plan["traj"]["q"]), "world": plan["world"]["id"],
                           "dry_max_penetration_cost_m": dry.get("max_penetration_cost_m"), "dry_scope": scope,
                           "command": res.get("cmd_id")})
        return res

    def _gripper(self, prim, arm, close: bool):
        res = self._execute(prim, {"action": "gripper", "target": arm, "args": {"arm": arm, "close": bool(close)}})
        return res

    def _gripper_state(self, arm) -> float:
        return float(self._obs().get("gripper", {}).get(arm, float("nan")))

    def _detect(self, prim, concept, sensors=None, actuate=False):
        # actuate=True: the target drives motion, so its covariance must carry coverage calibration (sigma alone is
        # a plausibility filter, not safety evidence). Verification reads (actuate=False) only need a fresh measurement.
        t = perceive(self.ctx, prim, concept, sensors or SENSORS, max_age_s=self.max_age_s, max_sigma_m=self.max_sigma_m,
                     require_calibrated=actuate)
        if t.get("obs_id"):
            self.evidence.append(t["obs_id"])
        return t

    def _grasp_pose(self, t):
        top = t["pos"][2] + (t["extent"][2] / 2 if len(t.get("extent") or []) == 3 else 0.0)
        return {"pos": [t["pos"][0], t["pos"][1], max(top - self.grasp_depth_m, t["pos"][2] - 0.05)], "quat": TOP_DOWN}

    # ---------------------------------------------------------------- primitives
    @primitive("detect(concept) -> {'pos': [x,y,z] m, 'cov': 3x3, 'sigma': m, 'obs_id', 'sensor', 'stamp', 'extent'}: fresh RGB-D measurement")
    def detect(self, concept):
        return self._detect("detect", str(concept))

    @primitive("plan_to(arm, pose) -> {'feasible', 'n_waypoints', 'world_id'}: collision-checked plan only, no motion")
    def plan_to(self, arm, pose):
        arm = self._arm("plan_to", arm)
        goal = pose if isinstance(pose, dict) and "quat" in pose else {"pos": list(pose["pos"] if isinstance(pose, dict) else pose), "quat": TOP_DOWN}
        o = self._refresh_world("plan_to", self._carve_boxes("plan_to", None))
        plan = self.planner.call("depth_plan_pose", side=arm, q_start=list(o["joints"][arm]), other_q=list(o["joints"][self._other(arm)]),
                                 goal=goal, attach=self._attach("plan_to", arm, o["joints"][arm]))
        bad = None if not plan.get("success") else (check_collision_verdict(plan, self.world["id"], self._sensor_now("plan_to"), self.max_age_s)
                                                    or check_trajectory(plan.get("traj"), self.limits, self.max_vel, o["joints"][arm]))
        return {"feasible": bool(plan.get("success")) and bad is None, "n_waypoints": len((plan.get("traj") or {}).get("q", [])),
                "world_id": (plan.get("world") or {}).get("id"), "reason": bad or plan.get("status")}

    @primitive("move_to(arm, pose): plan collision-free with cuRobo against the depth world, dry-run, execute", actuates=True)
    def move_to(self, arm, pose):
        arm = self._arm("move_to", arm)
        goal = pose if isinstance(pose, dict) and "quat" in pose else {"pos": list(pose["pos"] if isinstance(pose, dict) else pose), "quat": TOP_DOWN}
        o = self._refresh_world("move_to", self._carve_boxes("move_to", None))
        self._plan_execute("move_to", arm, goal, o, carry=bool(self.holding.get(arm)))
        return True

    def _tool_pose(self, prim, arm, q) -> np.ndarray:
        """World pose of `arm`'s TCP at joints q, from the planner's forward kinematics (4x4). Refuse if unavailable."""
        try:
            fk = self.planner.call("fk", side=arm, q=list(q))
            T = np.eye(4)
            T[:3, :3] = _quat_to_R(fk["quat"]); T[:3, 3] = np.asarray(fk["pos"], float)
        except Exception as e:
            raise PrimitiveFailed(prim, f"no forward kinematics for the {arm} tool ({type(e).__name__}); cannot place the held object") from None
        if not np.isfinite(T).all():
            raise PrimitiveFailed(prim, f"forward kinematics for the {arm} tool is not finite")
        return T

    def _hold(self, prim, arm, target, q):
        """Record the held object relative to the TOOL at the measured joints q: T_tool_obj = T_world_tool(q)^-1 *
        T_world_obj (object axes = world axes at that moment; only its measured position and extent are used)."""
        ext = _extent(target)
        if ext is None or target.get("pos") is None or len(target["pos"]) != 3:
            raise PrimitiveFailed(prim, f"held {target.get('concept') or 'object'} has no measured pose/extent")
        T_wt = self._tool_pose(prim, arm, q)
        T_wo = np.eye(4); T_wo[:3, 3] = np.asarray(target["pos"], float)
        rel = np.linalg.inv(T_wt) @ T_wo
        self.holding[arm] = dict(target, extent=ext, T_tool_obj=rel.tolist(), held_q=list(q))
        return self.holding[arm]

    def _attach(self, prim, arm, q_start):
        """The held object as a planner attachment at the START joints of this plan: T_world_obj = FK(q_start) *
        T_tool_obj, from the pose measured relative to the tool at grasp. Never the grasp-time world pose, never a
        default box; no measured tool-relative pose -> refuse."""
        h = self.holding.get(arm)
        if not h:
            return None
        ext = _extent(h)
        rel = h.get("T_tool_obj")
        if ext is None or rel is None:
            raise PrimitiveFailed(prim, f"held {h.get('concept') or 'object'} has no measured tool-relative pose/extent; refusing an assumed attachment")
        T = self._tool_pose(prim, arm, q_start) @ np.asarray(rel, float)
        return {"box": {"name": "held_" + arm, "pos": T[:3, 3].tolist(), "quat": _R_to_quat(T[:3, :3]), "dims": ext}}

    @primitive("grasp(arm, concept) -> target: perceive, approach from above, re-perceive, descend, close, lift, verify", actuates=True)
    def grasp(self, arm, concept):
        prim = "grasp"; arm = self._arm(prim, arm)
        if self.holding[arm]:
            raise PrimitiveFailed(prim, f"{arm} arm already holds {self.holding[arm]['concept']}")
        self._tool_pose(prim, arm, self._obs()["joints"][arm])      # FK must exist before anything moves (held-object pose)
        t = self._detect(prim, concept, actuate=True)
        g = self._grasp_pose(t)
        o = self._refresh_world(prim, self._carve_boxes(prim, t))
        self._gripper(prim, arm, close=False)
        self._plan_execute(prim, arm, offset(g, dz=self.approach_m), o)
        t2 = self._detect(prim, concept, actuate=True)         # closed-loop correction before the final approach
        if distance(t2, t) > self.replan_tol_m:
            self.trace.append({"kind": "correction", "moved_m": round(distance(t2, t), 4)})
            g = self._grasp_pose(t2); o = self._refresh_world(prim, self._carve_boxes(prim, t2))
            self._plan_execute(prim, arm, offset(g, dz=self.approach_m), o)
            t = t2
        o = self._obs()
        self._plan_execute(prim, arm, g, o, line=True)
        self._gripper(prim, arm, close=True)
        closed = self._gripper_state(arm)
        if not (closed < 0.97):
            raise PrimitiveFailed(prim, f"gripper closed fully ({closed:.2f}): nothing between the fingers", actuated=True)
        o_closed = self._obs()                     # object measured at t, tool at the measured joints after closing
        self._hold(prim, arm, dict(t, concept=concept), o_closed["joints"][arm])
        self._plan_execute(prim, arm, offset(g, dz=self.approach_m), o_closed, line=True, carry=True)
        t3 = self._detect(prim, concept)
        if t3["pos"][2] - t["pos"][2] < 0.5 * self.approach_m:
            self.holding[arm] = None
            raise PrimitiveFailed(prim, f"{concept} did not rise with the gripper (dz {t3['pos'][2] - t['pos'][2]:.3f} m)", actuated=True,
                                  evidence=[t3.get("obs_id")])
        # refine the tool-relative pose from the post-lift measurement at the post-lift joints
        self._hold(prim, arm, dict(t3, concept=concept, extent=_extent(t3) or _extent(t)), self._obs()["joints"][arm])
        return t3

    @primitive("place(arm, concept, target_concept) -> placed pose: perceive target surface, move above, lower, release, retreat, verify", actuates=True)
    def place(self, arm, concept, target_concept):
        prim = "place"; arm = self._arm(prim, arm)
        h = self.holding[arm]
        if not h:
            # Nothing tracked as held by THIS program (grasp() records the measured pose/extent). A closed gripper alone
            # gives neither the object's pose nor its size: refuse instead of inventing a held box.
            raise PrimitiveFailed(prim, f"{arm} arm holds nothing measured by this program; refusing to place without a measured held-object pose and extent")
        if h.get("concept") != concept:
            raise PrimitiveFailed(prim, f"{arm} arm holds {h.get('concept')!r}, not {concept!r}")
        held_ext = _extent(h)
        if held_ext is None:
            raise PrimitiveFailed(prim, f"held {concept} has no measured extent; refusing to compute a release height")
        dest = self._detect(prim, target_concept, actuate=True)
        dest_ext = _extent(dest)
        if dest_ext is None:
            raise PrimitiveFailed(prim, f"{target_concept} has no measured extent; refusing to assume its surface height")
        top = dest["pos"][2] + dest_ext[2] / 2
        g = {"pos": [dest["pos"][0], dest["pos"][1], top + held_ext[2] - self.grasp_depth_m + 0.01], "quat": TOP_DOWN}
        o = self._refresh_world(prim, self._carve_boxes(prim, None))
        self._plan_execute(prim, arm, offset(g, dz=self.approach_m), o, carry=True)
        self._plan_execute(prim, arm, g, self._obs(), line=True, carry=True)
        self._gripper(prim, arm, close=False)
        self.holding[arm] = None
        self._plan_execute(prim, arm, offset(g, dz=self.approach_m), self._obs(), line=True)
        t = self._detect(prim, concept)
        d_xy = math.hypot(t["pos"][0] - dest["pos"][0], t["pos"][1] - dest["pos"][1])
        if d_xy > 0.05:
            raise PrimitiveFailed(prim, f"{concept} rests {d_xy:.3f} m from the {target_concept} centre", actuated=True, evidence=[t.get("obs_id")])
        return t

    @primitive("press(arm, button_concept): perceive the button and its face normal, approach along the normal, push, retreat", actuates=True)
    def press(self, arm, button_concept, depth_m=0.008):
        prim = "press"; arm = self._arm(prim, arm)
        b = self._detect(prim, button_concept, ["bird_eye", f"{arm}_wrist"], actuate=True)
        n = self._press_normal(prim, button_concept, b)
        quat = _quat_tool_along(-n)
        pre = {"pos": (np.asarray(b["pos"]) + n * 0.06).tolist(), "quat": quat}
        push = {"pos": (np.asarray(b["pos"]) - n * depth_m).tolist(), "quat": quat}
        o = self._refresh_world(prim, self._carve_boxes(prim, b, margin=0.005))
        self._gripper(prim, arm, close=True)
        self._plan_execute(prim, arm, pre, o)
        self._plan_execute(prim, arm, push, self._obs(), line=True)
        self._plan_execute(prim, arm, pre, self._obs(), line=True)
        return True

    def _press_normal(self, prim, concept, b) -> np.ndarray:
        """The press direction must be MEASURED with calibrated uncertainty: a unit face normal from this observation
        (or from ctx.surface_normal returning {'normal', 'normal_cov', 'calibration_id'}) with a finite PSD 3x3
        covariance whose largest std is within max_normal_sigma, and a coverage calibration id for that covariance
        (the normal's own, else the record's covariance calibration). A bare vector is never enough."""
        src = {"normal": b.get("normal"), "normal_cov": b.get("normal_cov"),
               "calibration_id": b.get("normal_cov_calibration_id") or b.get("cov_calibration_id")}
        if src["normal"] is None and callable(getattr(self.ctx, "surface_normal", None)):
            got = self.ctx.surface_normal(concept, b)
            src = got if isinstance(got, dict) else {"normal": got, "normal_cov": None, "calibration_id": None}
        if src.get("normal") is None:
            raise PrimitiveFailed(prim, f"no measured face normal for {concept}; refusing to guess the press direction")
        try:
            n = np.asarray(src["normal"], float).reshape(-1)
        except (TypeError, ValueError):
            raise PrimitiveFailed(prim, f"face normal of {concept} is not numeric") from None
        if n.shape != (3,) or not np.isfinite(n).all() or not (0.5 < float(np.linalg.norm(n)) < 1.5):
            raise PrimitiveFailed(prim, f"face normal of {concept} is not a finite unit 3-vector")
        if src.get("normal_cov") is None:
            raise PrimitiveFailed(prim, f"face normal of {concept} has no covariance; uncertainty unknown, refusing to press")
        try:
            ncov = np.asarray(src["normal_cov"], float)
        except (TypeError, ValueError):
            raise PrimitiveFailed(prim, f"face normal covariance of {concept} is not numeric") from None
        if ncov.shape != (3, 3) or not np.isfinite(ncov).all() or not np.allclose(ncov, ncov.T, atol=1e-10) \
                or float(np.linalg.eigvalsh(ncov).min()) < -1e-12:
            raise PrimitiveFailed(prim, f"face normal covariance of {concept} is not a valid 3x3 PSD matrix")
        if float(np.sqrt(max(np.linalg.eigvalsh(ncov).max(), 0.0))) > self.max_normal_sigma:
            raise PrimitiveFailed(prim, f"face normal of {concept} too uncertain for a press direction")
        if not src.get("calibration_id"):
            raise PrimitiveFailed(prim, f"face normal covariance of {concept} is not calibrated (no coverage evidence); refusing to press")
        return n / np.linalg.norm(n)

    def verify_skill(self, skill, params):
        """Fresh-observation check after the program, for NORMALIZED params. When the request names no arm, the arm that
        actually acted is checked (the one this program's grasp() recorded / whose TCP is at the target); when it names
        an arm, only that arm counts."""
        concept = params.get("object")
        arm = params.get("arm")
        if skill == "pick" and concept:
            holders = [a for a in ARMS if (self.holding.get(a) or {}).get("concept") == concept]
            if arm:
                if arm not in holders:
                    return {"verified": False, "evidence": [], "reason": f"the requested {arm} arm does not hold the {concept}"
                            + (f" (held by {holders[0]})" if holders else "")}
            elif len(holders) != 1:
                return {"verified": False, "evidence": [], "reason": f"no single arm of this program holds the {concept} ({holders or 'none'})"}
            a = arm or holders[0]
            try:
                t = self._detect("verify", concept)
            except PrimitiveFailed as e:
                return {"verified": None, "reason": e.reason, "evidence": []}
            g = float(self._obs().get("gripper", {}).get(a, 0))
            held = 0.3 < g < 0.97
            return {"verified": bool(held), "arm": a, "evidence": [t.get("obs_id")],
                    "reason": f"{a} gripper closed on the {concept}" if held else f"{a} gripper not holding ({g:.2f})"}
        if skill in ("place", "handover") and concept and params.get("target"):
            try:
                t = self._detect("verify", concept); d = self._detect("verify", params["target"])
            except PrimitiveFailed as e:
                return {"verified": None, "reason": e.reason, "evidence": []}
            ok = math.hypot(t["pos"][0] - d["pos"][0], t["pos"][1] - d["pos"][1]) < 0.05
            return {"verified": ok, "reason": "object on target (fresh observation)" if ok else "object not on target",
                    "evidence": [t.get("obs_id"), d.get("obs_id")]}
        if skill == "press":
            chk = getattr(self.ctx, "check_effect", None)
            if callable(chk):
                r = chk("pressed", params.get("button")) or {}
                return {"verified": r.get("verified"), "reason": r.get("reason"), "evidence": r.get("evidence", [])}
            return {"verified": None, "reason": "no measured press effect available (machine state / button travel)", "evidence": []}
        if skill == "move_arm_to" and params.get("target"):
            try:
                d = self._detect("verify", params["target"])
                joints = self._obs()["joints"]
                tcp = {a: self._tool_pose("verify", a, joints[a])[:3, 3] for a in ([arm] if arm else ARMS)}
            except (PrimitiveFailed, KeyError, TypeError) as e:
                return {"verified": None, "reason": getattr(e, "reason", f"{type(e).__name__}: {e}"), "evidence": []}
            ok = [a for a, p in tcp.items() if math.hypot(p[0] - d["pos"][0], p[1] - d["pos"][1]) < 0.03
                  and 0.0 < p[2] - d["pos"][2] <= 0.30]
            return {"verified": bool(ok), "arm": ok[0] if ok else None, "evidence": [d.get("obs_id")],
                    "reason": (f"{ok[0]} TCP above the measured {params['target']}" if ok else
                               f"no {'requested ' + arm if arm else ''} arm TCP within 3 cm above the measured {params['target']}")}
        return {"verified": None, "reason": f"no verifier for {skill}", "evidence": []}


def _extent(t: Optional[Dict[str, Any]]) -> Optional[List[float]]:
    """A measured 3-D extent (finite, positive) or None. Never a default."""
    ext = (t or {}).get("extent")
    try:
        e = [float(v) for v in (ext or [])]
    except (TypeError, ValueError):
        return None
    return e if len(e) == 3 and all(math.isfinite(v) and v > 0 for v in e) else None


def _quat_to_R(q) -> np.ndarray:
    """(w, x, y, z) unit quaternion -> 3x3 rotation."""
    w, a, b, c = (float(v) for v in q)
    n = math.sqrt(w * w + a * a + b * b + c * c)
    if not math.isfinite(n) or n < 1e-9:
        raise ValueError("invalid quaternion")
    w, a, b, c = w / n, a / n, b / n, c / n
    return np.array([[1 - 2 * (b * b + c * c), 2 * (a * b - c * w), 2 * (a * c + b * w)],
                     [2 * (a * b + c * w), 1 - 2 * (a * a + c * c), 2 * (b * c - a * w)],
                     [2 * (a * c - b * w), 2 * (b * c + a * w), 1 - 2 * (a * a + b * b)]])


def _R_to_quat(R) -> List[float]:
    """3x3 rotation -> (w, x, y, z)."""
    R = np.asarray(R, float); t = float(np.trace(R))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2; q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2; q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
        elif i == 1:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2; q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2; q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    return [float(v) for v in q]


def _quat_tool_along(d):
    """Quaternion (w,x,y,z) rotating tool +z onto direction d."""
    z = np.array([0.0, 0.0, 1.0]); d = np.asarray(d, float) / np.linalg.norm(d)
    c = float(np.dot(z, d))
    if c < -0.999999:
        return [0.0, 1.0, 0.0, 0.0]
    a = np.cross(z, d); s = math.sqrt((1 + c) * 2)
    return [s / 2, a[0] / s, a[1] / s, a[2] / s]
