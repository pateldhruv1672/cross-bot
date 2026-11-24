"""BEHAVIOR-1K / OmniGibson adapter (R1Pro, the six RoboHarness tasks), built on the official evaluator
(omnigibson.learning.eval.Evaluator) so env construction, instance loading, observation preprocessing, time limit
(2x mean human length) and the q-score (TaskMetric) are exactly the benchmark's. Runs only in the `behavior` conda env.

Policies (paper Table 3 for BEHAVIOR: pi0.5 + TAMP):
  pi05_rlc        RLC pi0.5 checkpoints (IliaLarchenko/behavior_submission) served by serve_b1k.py over websocket
  og_primitives   TAMP analogue: OmniGibson StarterSemanticActionPrimitives (grasp, place_on_top, place_inside, open,
                  close, toggle_on/off, navigate_to) executed with the simulator's cuRobo planner
Subtask vocabulary = the BDDL ground goal predicates of the instance (one subtask per predicate, with the primitive
sequence that would achieve it); a subtask is done when its predicate evaluates true (benchmark's own predicate code).

NOT EXECUTED YET in this branch (no GPU / long simulation allowed while training runs); written against the installed
OmniGibson 3.8 source (feat/isaac-5.0). First run = short smoke on one instance of task 0.
"""
from __future__ import annotations
import time
from typing import Any, Dict, List, Optional
import numpy as np

from ..motion import make_planner
from ..state import StateLayout, raw_state
from .base import EnvAdapter, Observation

SIX_TASKS = {0: "turning_on_radio", 1: "picking_up_trash", 5: "setting_mousetraps", 16: "moving_boxes_to_storage",
             18: "tidying_bedroom", 22: "putting_shoes_on_rack"}
PRED_TO_PRIMS = {"ontop": ["navigate_to:{0}", "grasp:{0}", "place_on_top:{1}"],
                 "inside": ["navigate_to:{0}", "grasp:{0}", "place_inside:{1}"],
                 "toggled_on": ["navigate_to:{0}", "toggle_on:{0}"], "open": ["navigate_to:{0}", "open:{0}"],
                 "closed": ["navigate_to:{0}", "close:{0}"], "nextto": ["navigate_to:{0}", "grasp:{0}", "place_on_top:{1}"],
                 "under": ["navigate_to:{0}", "grasp:{0}", "place_on_top:{1}"]}


def _xyzw_to_wxyz(q):
    q = np.asarray(q, float); return np.array([q[3], q[0], q[1], q[2]])


class BehaviorEnv(EnvAdapter):
    name = "behavior_og"
    control_hz = 30.0

    def __init__(self, cfg: Dict[str, Any]):
        import omnigibson as og
        from hydra import compose, initialize_config_dir
        from omnigibson.learning import eval as og_eval
        from omnigibson.learning.utils.eval_utils import PROPRIOCEPTION_INDICES, TASK_NAMES_TO_INDICES
        import os
        self.og, self.cfg = og, cfg
        cfg_dir = os.path.join(os.path.dirname(og_eval.__file__), "configs")
        with initialize_config_dir(config_dir=cfg_dir, version_base="1.1"):
            ocfg = compose(config_name="base_config", overrides=[f"task.name={cfg['task_name']}", "policy=websocket",
                                                                    f"model.host={cfg.get('policy_host', '127.0.0.1')}",
                                                                    f"model.port={int(cfg.get('policy_port', 8000))}",
                                                                    f"partial_scene_load={str(cfg.get('partial_scene_load', True)).lower()}"]
                           + list(cfg.get("hydra_overrides", [])))
        self.E = og_eval.Evaluator(ocfg)
        self.PI = PROPRIOCEPTION_INDICES["R1Pro"]
        self.layout = StateLayout(2, [7, 7]); self.task_idx = TASK_NAMES_TO_INDICES[cfg["task_name"]]
        self.cams = list(cfg.get("cameras", ["head", "left_wrist", "right_wrist"]))
        self._prims = None; self.obs = None; self.steps = 0; self.done_preds = set()

    # ------------------------------------------------------------------ observation
    def _proprio(self, o):
        for k, v in o.items():
            if k.endswith("proprio"):
                return np.asarray(v.cpu().numpy() if hasattr(v, "cpu") else v, float)
        raise KeyError("no proprio in observation")

    def observe(self) -> Observation:
        o = self.E.obs; p = self._proprio(o); PI = self.PI
        ee = [{"pos": p[PI["eef_left_pos"]], "quat": _xyzw_to_wxyz(p[PI["eef_left_quat"]])},
              {"pos": p[PI["eef_right_pos"]], "quat": _xyzw_to_wxyz(p[PI["eef_right_quat"]])}]
        s = raw_state(ee, [p[PI["arm_left_qpos"]], p[PI["arm_right_qpos"]]])
        z = np.array([p[PI["gripper_left_qpos"]].mean(), p[PI["gripper_right_qpos"]].mean()])
        imgs = {}
        from omnigibson.learning.utils.eval_utils import ROBOT_CAMERA_NAMES
        for c in self.cams:
            key = ROBOT_CAMERA_NAMES["R1Pro"][c] + "::rgb"
            v = o.get(key)
            if v is not None:
                v = v.cpu().numpy() if hasattr(v, "cpu") else np.asarray(v)
                imgs[c] = v[..., :3].astype(np.uint8)
        return Observation(images=imgs, state_raw=s, gripper=z, policy_state=p, native=o,
                           info={"obs_ref": {"step": self.steps}}, cameras=[c for c in self.cams if c in imgs])

    # ------------------------------------------------------------------ episode
    def reset(self, episode):
        self.E.load_task_instance(int(episode["instance_id"]))
        self.E.reset(); self.steps = 0; self.done_preds = set()
        for m in self.E.metrics:
            m.start_callback(self.E.env)
        return self.observe()

    def instruction(self):
        return self.cfg.get("instruction") or self.E.env.task.activity_name.replace("_", " ")

    def _goal_preds(self):
        opts = self.E.env.task.ground_goal_state_options
        return list(opts[0]) if opts else []

    @staticmethod
    def _pred_desc(pred) -> Dict[str, Any]:
        name = getattr(pred, "STATE_NAME", None) or type(pred).__name__.lower()
        terms = [str(t) for t in (getattr(pred, "input_terms", None) or getattr(pred, "terms", None) or [])]
        return {"name": name, "terms": terms, "text": f"{name}({', '.join(terms)})"}

    def subtasks(self):
        out = []
        for pred in self._goal_preds():
            d = self._pred_desc(pred)
            prims = [p.format(*(d["terms"] + ["", ""])) for p in PRED_TO_PRIMS.get(d["name"].replace("_", ""), PRED_TO_PRIMS.get(d["name"], []))]
            out.append({"subtask": f"make {d['text']} true", "predicate": d, "primitive": prims})
        return out

    def _pred_for(self, subtask):
        for pred in self._goal_preds():
            if f"make {self._pred_desc(pred)['text']} true" == subtask:
                return pred
        return None

    def step(self, action):
        import torch as th
        self.E.robot_action = th.as_tensor(action, dtype=th.float32)
        obs, _, term, trunc, info = self.E.env.step(self.E.robot_action, n_render_iterations=1)
        self.E.obs = self.E._preprocess_obs(obs); self.steps += 1
        for m in self.E.metrics:
            m.step_callback(self.E.env)
        self._terminated = bool(term or trunc)
        return self.observe()

    def subtask_done(self, subtask):
        p = self._pred_for(subtask)
        ok = bool(p is not None and p.evaluate())
        if ok:
            self.done_preds.add(subtask)
        return ok

    def subtask_cap(self, subtask):
        return int(self.cfg.get("subtask_cap_steps", 3000))

    # ------------------------------------------------------------------ TAMP analogue
    @property
    def primitives(self):
        if self._prims is None:
            from omnigibson.action_primitives.starter_semantic_action_primitives import StarterSemanticActionPrimitives
            self._prims = StarterSemanticActionPrimitives(self.E.env, self.E.robot, enable_head_tracking=False)
        return self._prims

    def run_primitive(self, subtask, primitive: Optional[List[str]], params=None):
        from omnigibson.action_primitives.starter_semantic_action_primitives import StarterSemanticActionPrimitiveSet as S
        scope = self.E.env.task.object_scope; n = 0; t0 = time.time()
        for step in primitive or []:
            op, _, obj = step.partition(":")
            ent = scope.get(obj)
            target = getattr(ent, "wrapped_obj", ent)
            try:
                for a in self.primitives.apply_ref(getattr(S, op.upper()), target):
                    self.step(a.cpu().numpy() if hasattr(a, "cpu") else a); n += 1
                    if n >= self.subtask_cap(subtask):
                        return {"ok": False, "failure": "cap", "steps": n}
            except Exception as e:
                return {"ok": False, "failure": f"{op}: {e!r}"[:300], "steps": n, "wall_s": time.time() - t0}
        return {"ok": True, "steps": n, "wall_s": time.time() - t0}

    # ------------------------------------------------------------------ bridge
    def execute_joint_trajectory(self, traj):
        """traj rows are full-joint configurations from the OmniGibson cuRobo generator; executed through the robot's
        joint controllers via the primitives helper (same path the primitives use)."""
        n = 0
        for row in traj:
            q = row[0] if isinstance(row, (list, tuple)) else row
            a = self.primitives._q_to_action(q) if hasattr(self.primitives, "_q_to_action") else None
            if a is None:
                return {"ok": False, "reason": "no joint->action mapping in this OmniGibson version", "steps": n}
            self.step(a); n += 1
        return {"ok": True, "steps": n}

    def planning_context(self):
        return {}

    def make_planner(self, cfg):
        return make_planner(dict({"kind": "og_curobo"}, **(cfg or {})), robot=self.E.robot, env=self.E.env)

    def task_success(self):
        return bool(self.E.env.task.success)

    def progress_score(self):
        m = [x for x in self.E.metrics if type(x).__name__ == "TaskMetric"][0]
        m.end_callback(self.E.env)
        return float(m.final_q_score)

    def close(self):
        try:
            self.og.shutdown()
        except Exception:
            pass
