"""Small fakes shared by the RoboHarness tests (no simulator, no GPU, no network)."""
import numpy as np
from crossbot.roboharness.envs.base import EnvAdapter, Observation
from crossbot.roboharness.encoders import FakeEncoders
from crossbot.roboharness.memory import EpisodicBank, Node
from crossbot.roboharness.state import StateLayout, raw_state


def state_from_joints(j):
    j = np.asarray(j[0], float)
    return raw_state([{"pos": [j[0], j[1], 0.0], "quat": [1, 0, 0, 0]}], [j])


def make_bank(name, subtasks, enc, n_traj=3, length=20, seed=0):
    rng = np.random.default_rng(seed)
    b = EpisodicBank(name, 9, 1, {"siglip": enc.dims["siglip"], "dino": enc.dims["dino"]}, enc.dims["text"])
    for t in range(n_traj):
        for g in subtasks:
            ge = enc.text([g])[0]; nodes = []
            start = rng.uniform(-0.1, 0.1, 2)
            for k in range(length):
                j = start + np.array([0.02 * k, 0.01 * k])
                img = np.full((8, 8, 3), (k * 10) % 255, np.uint8)
                nodes.append(Node(g, state_from_joints([j]), np.array([0.0]), enc.image([img]), {"k": k}, ge))
            b.add_trajectory(nodes, source="fake")
    return b


class FakeEnv(EnvAdapter):
    name = "fake"

    def __init__(self, subtasks, fail_once=()):
        self.layout = StateLayout(1, [2]); self._sub = list(subtasks); self.fail_once = set(fail_once)
        self.j = np.zeros(2); self.done = set(); self.traj_exec = 0; self.attempts = {}

    def reset(self, episode):
        self.j = np.zeros(2); self.done = set(); self.attempts = {}
        return self.observe()

    def observe(self):
        img = np.full((8, 8, 3), 100, np.uint8)
        return Observation({"cam": img}, state_from_joints([self.j]), np.array([0.0]), self.j.copy(), cameras=["cam"])

    def instruction(self):
        return "do " + " then ".join(self._sub)

    def subtasks(self):
        return [{"subtask": s} for s in self._sub]

    def step(self, a):
        return self.observe()

    def subtask_done(self, s):
        n = self.attempts.get(s, 0)
        ok = not (s in self.fail_once and n <= 1)
        if ok:
            self.done.add(s)
        return ok

    def subtask_cap(self, s):
        return 5

    def execute_joint_trajectory(self, traj):
        self.traj_exec += 1
        if traj:
            self.j = np.asarray(traj[-1][0], float)
        return {"steps": len(traj)}

    def state_fn(self):
        return state_from_joints

    def task_success(self):
        return self.done >= set(self._sub)

    def progress_score(self):
        return len(self.done) / len(self._sub)


class CountingMacro:
    """Macro policy wrapper that counts attempts in the fake env (to let fail_once fail the first attempt)."""
