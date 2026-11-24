"""Heterogeneous policies wrapped as agentic skills (paper Sec. 4.3). Each keeps its native interface; RoboHarness
only needs start / act (closed loop) or execute (macro skills that run a whole subtask, e.g. TAMP / scripted expert).

  ACTServerPolicy        Cross-Bot ACT per skill via tools/eval/policy_server.py (LeRobot env, Spark)
  ScriptedExpertPolicy   coffee_lab scripted cuRobo expert v3 per stage (TAMP analogue; env executes it)
  OpenPIWebsocketPolicy  BEHAVIOR pi0.5 (RLC checkpoints served by openpi) through the OmniGibson websocket client
  OGPrimitivePolicy      BEHAVIOR TAMP analogue: OmniGibson StarterSemanticActionPrimitives (env executes it)
  ReplayPolicy           recorded dataset actions (CPU smoke only)
"""
from __future__ import annotations
import importlib, os
from typing import Any, Dict, Optional
import numpy as np

from .cards import PolicyCard


class PolicySkill:
    macro = False                      # True: execute() runs the whole subtask through the env adapter

    def __init__(self, card: PolicyCard, **kw):
        self.card, self.kw = card, kw
        self.params = {k: v["value"] for k, v in card.exposed_params.items()}

    @property
    def name(self) -> str:
        return self.card.name

    def set_param(self, name: str, value) -> None:
        self.params[name] = value

    def start(self, subtask: str, instruction: str = "") -> None:
        pass

    def act(self, obs) -> np.ndarray:
        raise NotImplementedError

    def execute(self, env, subtask: str, plan_step: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class ACTServerPolicy(PolicySkill):
    """Protocol of tools/eval/policy_server.py: hello / start{skill, task} / act{images, state} -> action[16]."""
    def __init__(self, card, port: int = 18790, authkey_file: str = "~/Dhruv/sim-eval/policy_server.key",
                 skill_map: Optional[Dict[str, int]] = None, cameras=("left_wrist", "right_wrist", "bird_eye"), **kw):
        super().__init__(card, **kw)
        self.port, self.keyf, self.skill_map, self.cameras = port, authkey_file, skill_map or {}, list(cameras)
        self.conn = None

    def _connect(self):
        if self.conn is None:
            from multiprocessing.connection import Client
            key = open(os.path.expanduser(self.keyf), "rb").read().strip()
            self.conn = Client(("127.0.0.1", int(self.port)), authkey=key)
            self.conn.send({"op": "hello"}); self.hello = self.conn.recv()

    def start(self, subtask, instruction=""):
        self._connect()
        if subtask not in self.skill_map:
            raise KeyError(f"{self.name}: no skill for subtask {subtask!r}")
        self.conn.send({"op": "start", "skill": int(self.skill_map[subtask]), "task": subtask}); self.conn.recv()

    def act(self, obs):
        imgs = {f"observation.images.{c}": [np.ascontiguousarray(obs.images[c][..., :3]).tobytes(), list(obs.images[c][..., :3].shape)]
                for c in self.cameras}
        self.conn.send({"op": "act", "images": imgs, "state": list(map(float, obs.policy_state))})
        r = self.conn.recv()
        if "error" in r:
            raise RuntimeError(r["error"])
        return np.asarray(r["action"], float)

    def close(self):
        if self.conn is not None:
            try:
                self.conn.send({"op": "bye"}); self.conn.recv(); self.conn.close()
            except Exception:
                pass
            self.conn = None


class ScriptedExpertPolicy(PolicySkill):
    macro = True

    def execute(self, env, subtask, plan_step):
        return env.run_expert_stage(subtask, params=self.params)


class OGPrimitivePolicy(PolicySkill):
    macro = True

    def execute(self, env, subtask, plan_step):
        return env.run_primitive(subtask, plan_step.get("primitive"), params=self.params)


class OpenPIWebsocketPolicy(PolicySkill):
    """pi0.5 served by openpi (RLC behavior-1k-solution serve script); obs = the BEHAVIOR evaluator's preprocessed obs."""
    def __init__(self, card, host: str = "127.0.0.1", port: int = 8000, **kw):
        super().__init__(card, **kw)
        self.host, self.port, self.pol = host, port, None

    def start(self, subtask, instruction=""):
        if self.pol is None:
            from omnigibson.learning.policies import WebsocketPolicy
            self.pol = WebsocketPolicy(host=self.host, port=self.port)
        self.pol.reset()

    def act(self, obs):
        return self.pol.forward(obs.native)


class ReplayPolicy(PolicySkill):
    def act(self, obs):
        return np.asarray(obs.info["recorded_action"], float)


class FakePolicy(PolicySkill):
    """Tests: succeeds on subtasks listed in kw['succeeds'] (macro)."""
    macro = True

    def execute(self, env, subtask, plan_step):
        ok = subtask in self.kw.get("succeeds", ())
        return {"ok": ok, "steps": 3}


def make_policy(card: PolicyCard, overrides: Optional[Dict[str, Any]] = None) -> PolicySkill:
    impl = dict(card.impl); cls = impl.pop("class")
    args = dict(impl.get("args", {}) or {}); args.update(overrides or {})
    mod, _, name = cls.rpartition(".")
    C = getattr(importlib.import_module(mod or __name__), name) if mod else globals()[name]
    return C(card, **args)
