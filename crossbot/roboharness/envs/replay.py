"""Recorded-episode environment for the CPU inference smoke: replays one serving run (4 skill episodes) of the coffee
dataset. Policies receive the recorded observations; ReplayPolicy returns the recorded actions; the bridge trajectory is
planned but NOT executed (symbolic: recorded states cannot be changed). Results are labelled smoke and say nothing
about policy quality."""
from __future__ import annotations
from typing import Any, Dict, List
import numpy as np

from ..kinematics import BimanualXArmFK
from ..motion import LinearJointPlanner, make_planner
from ..state import StateLayout
from .base import EnvAdapter, Observation
from .lerobot_data import CAMS, LeRobotEpisodes


class _LazyImages(dict):
    def __init__(self, data, ep, frame, cams):
        super().__init__(); self._d, self._ep, self._f, self._cams = data, ep, frame, cams

    def __getitem__(self, k):
        if not dict.__contains__(self, k):
            dict.__setitem__(self, k, self._d.image(self._ep, self._f, k))
        return dict.__getitem__(self, k)

    def keys(self):
        return list(self._cams)


class ReplayCoffeeEnv(EnvAdapter):
    name = "coffee_replay"
    control_hz = 15.0

    def __init__(self, dataset_root: str, cams=CAMS, instruction: str = "make a coffee, put it on the handover spot, then place it on the tray"):
        self.data = LeRobotEpisodes(dataset_root); self.cams = list(cams)
        self.fk = BimanualXArmFK(); self.layout = StateLayout(2, [7, 7]); self._instr = instruction
        self.run: List[int] = []; self.k = 0; self.f = 0; self.done = set(); self.bridge_log = []

    def reset(self, episode: Dict[str, Any]) -> Observation:
        self.run = list(episode["episodes"]); self.k = 0; self.f = 0; self.done = set()
        self._S = {e: self.data.states(e) for e in self.run}; self._A = {e: self.data.actions(e) for e in self.run}
        return self.observe()

    def instruction(self):
        return self._instr

    def subtasks(self):
        return [{"subtask": self.data.task(e)} for e in self.run]

    def _cur(self):
        return self.run[self.k]

    def observe(self) -> Observation:
        e = self._cur(); f = min(self.f, len(self._S[e]) - 1); x = self._S[e][f]
        s, z = self.fk.raw_state(x)
        return Observation(images=_LazyImages(self.data, e, f, self.cams), state_raw=s, gripper=z, policy_state=x,
                           info={"recorded_action": self._A[e][f], "obs_ref": {"episode": int(e), "frame": int(f)}}, cameras=self.cams)

    def _goto(self, subtask):
        for i, e in enumerate(self.run):
            if self.data.task(e) == subtask:
                if i != self.k:
                    self.k, self.f = i, 0
                return

    def step(self, action):
        self.f += 1
        return self.observe()

    def subtask_done(self, subtask) -> bool:
        e = self._cur()
        ok = self.data.task(e) == subtask and self.f >= len(self._S[e]) - 1
        if ok:
            self.done.add(subtask)
        return ok

    def subtask_cap(self, subtask) -> int:
        self._goto(subtask)
        return len(self._S[self._cur()]) + 5

    def execute_joint_trajectory(self, traj):
        self.bridge_log.append(len(traj))
        return {"symbolic": True, "steps": len(traj), "note": "replay env: bridge planned, recorded state unchanged"}

    def state_fn(self):
        def f(joints):
            x = np.zeros(16); x[0:7] = joints[0]; x[8:15] = joints[1]
            return self.fk.raw_state(x)[0]
        return f

    def make_planner(self, cfg):
        return make_planner(cfg) if cfg else LinearJointPlanner()

    def task_success(self) -> bool:
        return len(self.done) == len(self.run)

    def progress_score(self) -> float:
        return len(self.done) / max(len(self.run), 1)

    def close(self):
        pass
