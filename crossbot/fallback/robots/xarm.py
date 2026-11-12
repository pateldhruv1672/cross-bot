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
"""
from __future__ import annotations
import math
from typing import Any, Dict, List, Optional

import numpy as np

from ..api import ARMS, PrimitiveFailed, RobotAPI, distance, offset, primitive
from ..perception import perceive
from ..safety import check_collision_verdict, check_trajectory

TOP_DOWN = [0.0, 1.0, 0.0, 0.0]          # tool z pointing down (w, x, y, z), as the datagen top-down grasps
SENSORS = ["bird_eye", "left_wrist", "right_wrist"]


def _limits():
    from crossbot.hal.contract import XARM7_LIMITS_RAD, XARM7_MAX_VEL_RAD_S
    return np.asarray(XARM7_LIMITS_RAD, float), float(XARM7_MAX_VEL_RAD_S)


class XArmCellAPI(RobotAPI):
    robot_label = "bimanual xArm-7 cell (left and right arm, parallel grippers, 3 RealSense D435i)"
    skills = {
        "pick": "pick up the {object} with the {arm} arm",
        "place": "put the {object} held by the {arm} arm on the {target}",
        "handover": "move the {object} from the table to the {target} with the {arm} arm",
        "press": "press the {button} with the {arm} arm",
        "move_arm_to": "move the {arm} arm above the {target}",
    }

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

    def _refresh_world(self, prim, carve: List[Dict[str, Any]]):
        o = self._obs()
        frames = [f for f in o.get("frames", []) if f.get("depth_m") is not None]
        if not frames:
            raise PrimitiveFailed(prim, "no depth frames to build the collision world")
        w = self.planner.call("depth_update", frames=frames, joints={a: list(o["joints"][a]) for a in ARMS}, carve=carve)
        if w.get("error") or not w.get("id"):
            raise PrimitiveFailed(prim, f"depth world update failed: {w.get('error') or w}")
        self.world = w
        self.evidence.append(w["id"])
        return o

    def _carve_boxes(self, target: Optional[Dict[str, Any]], margin=0.015):
        boxes = []
        items = [target] + [h for h in self.holding.values() if h]
        for t in items:
            if not t:
                continue
            ext = t.get("extent") or [0.08, 0.08, 0.12]
            c = t["pos"]
            boxes.append({"min": [c[i] - ext[i] / 2 - margin for i in range(3)], "max": [c[i] + ext[i] / 2 + margin for i in range(3)]})
        return boxes

    def _plan_execute(self, prim, arm, goal, o, line=False, attach=None, gripper=None):
        q0 = list(o["joints"][arm]); oq = list(o["joints"][self._other(arm)])
        op = "depth_plan_line" if line else "depth_plan_pose"
        kw = {"waypoints": [goal]} if line else {"goal": goal}
        plan = self.planner.call(op, side=arm, q_start=q0, other_q=oq, attach=attach, **kw)
        if plan.get("error"):
            raise PrimitiveFailed(prim, f"planner error: {plan['error']}")
        if not plan.get("success"):
            raise PrimitiveFailed(prim, f"no collision-free plan to {np.round(goal['pos'], 3).tolist()} ({plan.get('status')})")
        bad = check_collision_verdict(plan) or check_trajectory(plan.get("traj"), self.limits, self.max_vel, q0, max_vel_scale=1.0)
        if bad:
            raise PrimitiveFailed(prim, f"trajectory refused: {bad}")
        dry = self.planner.call("depth_check", side=arm, q=plan["traj"]["q"], other_q=oq)
        if dry.get("error") or dry.get("collision"):
            raise PrimitiveFailed(prim, f"dry run against the depth world failed: {dry.get('error') or dry.get('min_distance_m')}")
        step = {"action": "follow_trajectory", "target": arm, "args": {"arm": arm, "dt": plan["traj"]["dt"] / self.vel_scale,
                "q": plan["traj"]["q"], "world_id": plan["world"]["id"], "planner": op, "gripper": gripper}}
        res = self._execute(prim, step)
        self.trace.append({"kind": "motion", "arm": arm, "op": op, "n": len(plan["traj"]["q"]), "world": plan["world"]["id"],
                           "dry_min_distance_m": dry.get("min_distance_m"), "command": res.get("command_id")})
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
        o = self._refresh_world("plan_to", self._carve_boxes(None))
        plan = self.planner.call("depth_plan_pose", side=arm, q_start=list(o["joints"][arm]), other_q=list(o["joints"][self._other(arm)]), goal=goal)
        bad = None if not plan.get("success") else (check_collision_verdict(plan) or check_trajectory(plan.get("traj"), self.limits, self.max_vel, o["joints"][arm]))
        return {"feasible": bool(plan.get("success")) and bad is None, "n_waypoints": len((plan.get("traj") or {}).get("q", [])),
                "world_id": (plan.get("world") or {}).get("id"), "reason": bad or plan.get("status")}

    @primitive("move_to(arm, pose): plan collision-free with cuRobo against the depth world, dry-run, execute", actuates=True)
    def move_to(self, arm, pose):
        arm = self._arm("move_to", arm)
        goal = pose if isinstance(pose, dict) and "quat" in pose else {"pos": list(pose["pos"] if isinstance(pose, dict) else pose), "quat": TOP_DOWN}
        o = self._refresh_world("move_to", self._carve_boxes(None))
        self._plan_execute("move_to", arm, goal, o, attach=self._attach(arm))
        return True

    def _attach(self, arm):
        h = self.holding.get(arm)
        if not h:
            return None
        ext = h.get("extent") or [0.08, 0.08, 0.1]
        return {"box": {"name": "held_" + arm, "pos": h["pos"], "quat": [1, 0, 0, 0], "dims": list(ext)}}

    @primitive("grasp(arm, concept) -> target: perceive, approach from above, re-perceive, descend, close, lift, verify", actuates=True)
    def grasp(self, arm, concept):
        prim = "grasp"; arm = self._arm(prim, arm)
        if self.holding[arm]:
            raise PrimitiveFailed(prim, f"{arm} arm already holds {self.holding[arm]['concept']}")
        t = self._detect(prim, concept, actuate=True)
        g = self._grasp_pose(t)
        o = self._refresh_world(prim, self._carve_boxes(t))
        self._gripper(prim, arm, close=False)
        self._plan_execute(prim, arm, offset(g, dz=self.approach_m), o)
        t2 = self._detect(prim, concept, actuate=True)         # closed-loop correction before the final approach
        if distance(t2, t) > self.replan_tol_m:
            self.trace.append({"kind": "correction", "moved_m": round(distance(t2, t), 4)})
            g = self._grasp_pose(t2); o = self._refresh_world(prim, self._carve_boxes(t2))
            self._plan_execute(prim, arm, offset(g, dz=self.approach_m), o)
            t = t2
        o = self._obs()
        self._plan_execute(prim, arm, g, o, line=True)
        self._gripper(prim, arm, close=True)
        closed = self._gripper_state(arm)
        if not (closed < 0.97):
            raise PrimitiveFailed(prim, f"gripper closed fully ({closed:.2f}): nothing between the fingers", actuated=True)
        self.holding[arm] = dict(t, concept=concept)
        self._plan_execute(prim, arm, offset(g, dz=self.approach_m), self._obs(), line=True, attach=self._attach(arm))
        t3 = self._detect(prim, concept)
        if t3["pos"][2] - t["pos"][2] < 0.5 * self.approach_m:
            self.holding[arm] = None
            raise PrimitiveFailed(prim, f"{concept} did not rise with the gripper (dz {t3['pos'][2] - t['pos'][2]:.3f} m)", actuated=True,
                                  evidence=[t3.get("obs_id")])
        self.holding[arm]["pos"] = t3["pos"]
        return t3

    @primitive("place(arm, concept, target_concept) -> placed pose: perceive target surface, move above, lower, release, retreat, verify", actuates=True)
    def place(self, arm, concept, target_concept):
        prim = "place"; arm = self._arm(prim, arm)
        if not self.holding[arm]:
            o = self._obs()
            if float(o.get("gripper", {}).get(arm, 0.0)) < 0.3:
                raise PrimitiveFailed(prim, f"{arm} arm is not holding anything")
            self.holding[arm] = {"concept": concept, "pos": [0, 0, 0], "extent": [0.08, 0.08, 0.1]}
        dest = self._detect(prim, target_concept, actuate=True)
        h = self.holding[arm]
        height = (h.get("extent") or [0, 0, 0.1])[2]
        top = dest["pos"][2] + ((dest.get("extent") or [0, 0, 0])[2] / 2 if dest.get("extent") else 0)
        g = {"pos": [dest["pos"][0], dest["pos"][1], top + height - self.grasp_depth_m + 0.01], "quat": TOP_DOWN}
        o = self._refresh_world(prim, self._carve_boxes(None))
        self._plan_execute(prim, arm, offset(g, dz=self.approach_m), o, attach=self._attach(arm))
        self._plan_execute(prim, arm, g, self._obs(), line=True, attach=self._attach(arm))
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
        n = b.get("normal")
        nc = b.get("normal_cov")
        if n is not None and nc is not None:
            ncov = np.asarray(nc, float)
            if ncov.shape != (3, 3) or not np.isfinite(ncov).all() or float(np.sqrt(max(np.linalg.eigvalsh(ncov).max(), 0.0))) > self.max_normal_sigma:
                raise PrimitiveFailed(prim, f"face normal of {button_concept} too uncertain for a press direction")
        if not n and hasattr(self.ctx, "surface_normal"):
            n = self.ctx.surface_normal(button_concept, b)
        if not n:
            raise PrimitiveFailed(prim, f"no measured face normal for {button_concept}; refusing to guess the press direction")
        n = np.asarray(n, float); n = n / np.linalg.norm(n)
        quat = _quat_tool_along(-n)
        pre = {"pos": (np.asarray(b["pos"]) + n * 0.06).tolist(), "quat": quat}
        push = {"pos": (np.asarray(b["pos"]) - n * depth_m).tolist(), "quat": quat}
        o = self._refresh_world(prim, self._carve_boxes(b, margin=0.005))
        self._gripper(prim, arm, close=True)
        self._plan_execute(prim, arm, pre, o)
        self._plan_execute(prim, arm, push, self._obs(), line=True)
        self._plan_execute(prim, arm, pre, self._obs(), line=True)
        return True

    def verify_skill(self, skill, params):
        concept = params.get("object")
        if skill in ("pick",) and concept:
            arm = params.get("arm")
            try:
                t = self._detect("verify", concept)
            except PrimitiveFailed as e:
                return {"verified": None, "reason": e.reason, "evidence": []}
            held = arm and float(self._obs().get("gripper", {}).get(arm, 0)) > 0.3 and float(self._obs().get("gripper", {}).get(arm, 0)) < 0.97
            return {"verified": bool(held), "reason": "gripper closed on an object" if held else "gripper not holding",
                    "evidence": [t.get("obs_id")]}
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
            if chk:
                r = chk("pressed", params.get("button"))
                return {"verified": r.get("verified"), "reason": r.get("reason"), "evidence": r.get("evidence", [])}
            return {"verified": None, "reason": "no measured press effect available (machine state / button travel)", "evidence": []}
        return {"verified": None, "reason": f"no verifier for {skill}", "evidence": []}


def _quat_tool_along(d):
    """Quaternion (w,x,y,z) rotating tool +z onto direction d."""
    z = np.array([0.0, 0.0, 1.0]); d = np.asarray(d, float) / np.linalg.norm(d)
    c = float(np.dot(z, d))
    if c < -0.999999:
        return [0.0, 1.0, 0.0, 0.0]
    a = np.cross(z, d); s = math.sqrt((1 + c) * 2)
    return [s / 2, a[0] / s, a[1] / s, a[2] / s]
