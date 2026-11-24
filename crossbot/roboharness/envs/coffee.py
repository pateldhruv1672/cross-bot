"""Isaac coffee_lab adapter (bimanual xArm-7 serving chain), run INSIDE tools/datagen/multitable.py like the ACT
policy runner (tools/eval/policy_client.py): same scene build, reset, 120 Hz physics, 15 Hz recorder observations,
8-substep interpolation of each 15 Hz joint target, the same 4 preregistered skills, the same completion conditions
(privileged sim state, used for stage termination/evaluation only, never as policy input) and the same brew-wait rule.

Policy-config JSON passed to multitable --policy-config:
    {"runner": "roboharness", "config": "configs/roboharness/coffee_isaac.yaml", "run_dir": "~/Dhruv/sim-eval/roboharness/<run>"}

Scripted-expert stages (TAMP analogue) call the expert's own stage functions with object poses perturbed by 5-10 %
relative noise, as the paper does for simulator-provided poses (DEVIATIONS.md D-ENV-2).
"""
from __future__ import annotations
import json, math, os, sys, time
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from ..kinematics import BimanualXArmFK
from ..motion import CuroboServicePlanner, make_planner
from ..state import StateLayout
from .base import EnvAdapter, Observation

ROOT = Path(__file__).resolve().parents[3]


def _pc():
    sys.path.insert(0, str(ROOT / "tools" / "eval"))
    import policy_client as PC
    return PC


class CoffeeEnv(EnvAdapter):
    name = "coffee_isaac"
    control_hz = 15.0

    def __init__(self, ep, cfg: Dict[str, Any]):
        PC = _pc(); self.PC = PC
        from crossbot.hal.contract import gripper_sim_from_norm
        self.g2sim = gripper_sim_from_norm
        self.ep, self.cfg = ep, cfg
        self.layout = StateLayout(2, [7, 7]); self.fk = BimanualXArmFK()
        self.skills = [s[0] for s in PC.SKILLS]; self.tasks = {s[1]: i for i, s in enumerate(PC.SKILLS)}
        self.caps = {s[1]: s[2] for s in PC.SKILLS}
        self.rng = np.random.default_rng(int(cfg.get("seed", 0)))
        self.noise = tuple(cfg.get("pose_noise_frac", (0.05, 0.10)))
        self.tap = None; self.prev = None; self.ok = {}; self.brew_ok = None
        self.st = {"pos_prev": None, "max_btn": 0.0}; self.held = 0; self.still = 0

    # ------------------------------------------------------------------ plumbing (mirrors policy_client.PolicyRun)
    def _tick(self, target):
        n0 = self.tap.n; i = 0; sub = 8
        while self.tap.n == n0:
            f = min(1.0, (i + 1) / sub); v = self.prev + (target - self.prev) * f
            self.ep.tgt["left"] = (v[0:7].copy(), self.g2sim(v[7])); self.ep.tgt["right"] = (v[8:15].copy(), self.g2sim(v[15]))
            self.ep.step(1); i += 1
        self.prev = np.asarray(target, float).copy()

    def _state16(self):
        a = self.tap.last["armst"]
        return np.asarray(a["left"]["q"] + [a["left"]["gripper"]] + a["right"]["q"] + [a["right"]["gripper"]], float)

    def _cond(self, k):
        PC, L = self.PC, self.tap.last
        p = np.asarray(L["object_pose"]["pos"], float); q = L["object_pose"]["quat"]
        sp = 0.0 if self.st["pos_prev"] is None else float(np.linalg.norm(p - self.st["pos_prev"])) * PC.FPS
        self.st["pos_prev"] = p; rest = sp < PC.REST_MPS and PC._tilt(q) < PC.UPRIGHT
        gl, gr = L["armst"]["left"]["gripper"], L["armst"]["right"]["gripper"]; b = L.get("buttons") or {}
        g = self.ep.sc["goal"]; tray = self.ep.sc["fixtures"]["tray"]["pos"]
        near = lambda xy, t: float(np.linalg.norm(p[:2] - np.asarray(xy[:2], float))) < t
        if k == 0: return gl < PC.GRIP_OPEN and near(g["spout"]["xy"], PC.POS_TOL) and rest
        if k == 1:
            bt = float(b.get("one_cup", 0.0)); self.st["max_btn"] = max(self.st["max_btn"], bt)
            oth = max([v for kk, v in b.items() if kk != "one_cup"] or [0.0])
            return self.st["max_btn"] >= PC.PRESS_M and bt < PC.RELEASED_M and (L.get("machine") or {}).get("brewing") == "one_cup" and oth < PC.RELEASED_M
        if k == 2: return gl < PC.GRIP_OPEN and near(g["xy"], PC.POS_TOL) and rest
        return gr < PC.GRIP_OPEN and near(tray, 0.25) and rest

    # ------------------------------------------------------------------ interface
    def reset(self, episode):
        if self.ep.w is None:
            raise RuntimeError("RoboHarness coffee rollout needs recording on (observations come from the recorder)")
        self.tap = self.PC._Tap(self.ep); self.ep.acting = "both"
        self.prev = np.concatenate([self.ep.tgt["left"][0], [0.0], self.ep.tgt["right"][0], [0.0]]).astype(float)
        self.ok = {}; self.brew_ok = None; self.held = self.still = 0; self.st = {"pos_prev": None, "max_btn": 0.0}
        self._tick(self.prev)
        return self.observe()

    def observe(self):
        L = self.tap.last; x = self._state16(); s, z = self.fk.raw_state(x)
        imgs = {c: np.ascontiguousarray(L["frames"][c]["rgb"][..., :3]) for c in self.PC.CAMS}
        return Observation(images=imgs, state_raw=s, gripper=z, policy_state=x,
                           object_poses={"cup": {"pos": list(L["object_pose"]["pos"]), "quat": list(L["object_pose"]["quat"])}},
                           info={"obs_ref": {"tick": int(self.tap.n)}}, cameras=list(self.PC.CAMS))

    def instruction(self):
        return self.cfg.get("instruction", "make a coffee with the one cup button, put it on the handover spot, then place it on the tray")

    def subtasks(self):
        return [{"subtask": t} for t in self.tasks]

    def _k(self, subtask):
        return self.tasks[subtask]

    def step(self, action):
        a = np.asarray(action, float)
        self.still = self.still + 1 if float(np.max(np.abs(a - self.prev))) < self.PC.STILL_RAD else 0
        self._tick(a)
        self.held = self.held + 1 if self._cond(self._cur_k) else 0
        return self.observe()

    def subtask_cap(self, subtask):
        self._cur_k = self._k(subtask); self.held = self.still = 0
        self.ep.phase = f"roboharness_{self.skills[self._cur_k]}"; self.ep.chain_stage = self.skills[self._cur_k]
        return int(self.caps[subtask])

    def subtask_done(self, subtask):
        k = self._k(subtask)
        if getattr(self, "_macro_check", False):
            self._macro_check = False
            held = 0
            for _ in range(self.PC.HOLD_T):                # hold still and require the condition for HOLD_T frames
                self._tick(self.prev); held = held + 1 if self._cond(k) else 0
            ok = held >= self.PC.HOLD_T
        else:
            ok = self.held >= self.PC.HOLD_T and self.still >= self.PC.STILL_T
        if ok:
            self.ok[subtask] = True
        return ok

    def after_subtask(self, subtask, ok):
        """After a successful press: wait for the brew with the expert's exact rule (no policy acts; same as ACT eval)."""
        if self._k(subtask) != 1 or not ok:
            return {}
        import collect as CL
        ep = self.ep; ep.phase = "wait_brew"; ep.chain_stage = "fill"; w = 0
        while ep.panel.state.brewing and w < self.PC.BREW_MAX_T:
            self._tick(self.prev); w += 1
        if ep.fill_dynamic and not ep.panel.state.brewing and 0.0 < CL.BREW_TARGET_FRACTION - (ep.fill_fraction or 0.0) <= 0.02 \
                and not any(b_.get("event") == "cup_not_under_spout" for b_ in ep.brew_log):
            ep.set_fill(CL.BREW_TARGET_FRACTION); ep.brew_log.append({"event": "brew_end_final_step", "fraction": CL.BREW_TARGET_FRACTION}); self._tick(self.prev)
        filled = (not ep.fill_dynamic) or (ep.fill_fraction or 0.0) >= CL.BREW_TARGET_FRACTION - 1e-6
        self.brew_ok = (not ep.panel.state.brewing) and filled
        return {"ok": self.brew_ok, "brew_wait_ticks": w, "fill_fraction": ep.fill_fraction}

    # ------------------------------------------------------------------ scripted expert stages (TAMP analogue)
    def _noisy(self, pos, side):
        """Relative pose noise: offset of magnitude U(lo, hi) * distance(arm base, object) in a random horizontal direction."""
        base = self.fk.bases[side][:3, 3]; p = np.asarray(pos, float)
        mag = self.rng.uniform(*self.noise) * float(np.linalg.norm(p[:2] - base[:2]))
        ang = self.rng.uniform(0, 2 * math.pi)
        return (p + np.array([math.cos(ang), math.sin(ang), 0.0]) * mag).tolist()

    def run_expert_stage(self, subtask, params=None):
        import collect as CL
        ep, sc = self.ep, self.ep.sc; g = sc["goal"]; a_arm = g.get("arm") or "left"; b_arm = "right" if a_arm == "left" else "left"
        k = self._k(subtask); self.subtask_cap(subtask)
        o = CL._obj_now(ep, sc["objects"][0])
        side = b_arm if k == 3 else a_arm
        if self.noise[1] > 0:
            o["pos"] = self._noisy(o["pos"], side)
        if params and params.get("grasp_z_offset_m"):
            o["pos"][2] = float(o["pos"][2]) + float(params["grasp_z_offset_m"])
        if k == 0:
            r = CL.run_to_spout(ep, o=o, goal={"type": "place", "xy": g["spout"]["xy"], "z_base": g["spout"]["z_base"], "arm": a_arm}, side=a_arm)
        elif k == 1:
            r = CL.run_press(ep, button="one_cup", expect={"brewing": "one_cup"}, side=a_arm)
        elif k == 2:
            r = CL.run_from_spout(ep, o=o, goal={"type": "place", "xy": g["xy"], "z_base": g["z_base"]}, side=a_arm)
        else:
            t = sc["fixtures"]["tray"]
            r = CL.run_side_place(ep, o, {"type": "place", "xy": [float(t["pos"][0]), float(t["pos"][1])],
                                          "z_base": float(t["pos"][2]) + CL.randomize.TRAY_BASE_M, "arm": b_arm}, b_arm, lidded=False)
        # resynchronise the joint-target interpolator with where the expert left the arms
        self.prev = np.concatenate([ep.tgt["left"][0], [self._state16()[7]], ep.tgt["right"][0], [self._state16()[15]]]).astype(float)
        self._macro_check = True
        return {"ok": bool(r.get("ok")), "failure": r.get("failure"), "expert": "curobo scripted v3", "noise_frac": list(self.noise)}

    # ------------------------------------------------------------------ bridge execution
    def execute_joint_trajectory(self, traj):
        x = self._state16(); n = 0
        self.ep.phase = "roboharness_bridge"
        for wp in traj:
            tgt = np.concatenate([np.asarray(wp[0], float), [self.prev[7]], np.asarray(wp[1], float), [self.prev[15]]])
            self._tick(tgt); n += 1
        return {"steps": n, "final_state16": self._state16().round(4).tolist()}

    def planning_context(self):
        import collect as CL
        sc = self.ep.sc; z = self._state16()[[7, 15]]
        held = bool(max(z) > 0.5)
        objs = [CL.W.object_box(x) for x in sc["objects"]] if not held else [CL.W.object_box(x) for x in sc["objects"][1:]]
        return {"obstacles": CL.W.static_obstacles(CL.geo) + CL.W.fixture_obstacles(sc) + objs, "held_object_modelled": False}

    def state_fn(self):
        def f(joints):
            x = np.zeros(16); x[0:7] = joints[0]; x[8:15] = joints[1]
            return self.fk.raw_state(x)[0]
        return f

    def make_planner(self, cfg):
        return make_planner(dict({"kind": "curobo_service", "host": "100.104.2.79", "port": 18735}, **(cfg or {})))

    def task_success(self):
        return all(self.ok.get(t) for t in self.tasks) and bool(self.brew_ok)

    def progress_score(self):
        return sum(bool(self.ok.get(t)) for t in self.tasks) / len(self.tasks)


class CoffeeRoboHarnessRun:
    """multitable.py --policy-config entry: one harness persists across the episodes of the process (memory updates,
    card statistics and validated evolution carry over between trials of the same task, as in the paper)."""
    def __init__(self, cfg_path):
        import yaml
        self.pc = json.load(open(cfg_path))
        cp = Path(self.pc["config"]); cp = cp if cp.is_absolute() else ROOT / cp
        self.cfg = yaml.safe_load(cp.read_text())
        self.run_dir = Path(os.path.expanduser(self.pc.get("run_dir", "~/Dhruv/sim-eval/roboharness/run")))
        self.h = None; self.n = 0

    def run(self, ep, out_dir=None):
        from ..orchestrator import RoboHarness
        env = CoffeeEnv(ep, self.cfg.get("env", {}))
        if self.h is None:
            self.h = RoboHarness.from_config(self.cfg, env, self.run_dir, ROOT)
        else:
            self.h.env = env
        self.n += 1
        try:
            res = self.h.run_episode({"id": f"ep{self.n:04d}", "task": "serve_coffee_open_cup"})
        finally:
            for p in self.h.policies.values():
                p.close()
            self.h.save_state(self.run_dir / "state")
        fail = None if res["success"] else next((f"roboharness failed at {s['subtask']}" for s in res["stages"] if not s["ok"]), "roboharness failed")
        return {"ok": res["success"], "failure": fail, "roboharness": res}
