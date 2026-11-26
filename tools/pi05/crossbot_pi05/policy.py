"""Inference for the pi0.5 xArm policy with the RLC execution scheme (b1k.shared.eval_b1k_wrapper.B1KPolicyWrapper,
adapted to our robot and protocol):
  * predict 30 actions, execute the first 26, keep actions 26-29 as `initial_actions` for the next prediction;
  * soft, correlation-aware inpainting inside PiBehavior.sample_actions: the kept actions constrain the first 70% of the
    20 denoising steps (time_threshold_inpaint 0.3) and the rest of the chunk is guided by the Gaussian conditional of
    the action correlation matrix;
  * stage (System 2) tracking: the model predicts the stage from images + task embedding; a vote over the last 3
    predictions (2 votes to advance, 3 to skip or go back) updates the stage, which is fed back as model input.
Dropped (see docs/pi05/TECHNIQUES.md): 1.3x cubic speed-up and the BEHAVIOR-specific correction rules.
Images: raw camera frames -> openpi resize_with_pad 224x224 (as in the frame cache). State 16-D, actions 16-D absolute."""
import os, sys, time
from collections import deque
import numpy as np
from . import CAMERAS, IMAGE_SIZE, NUM_STAGES, SKILLS, install_rlc

install_rlc()
import jax.numpy as jnp  # noqa: E402
from openpi_client.image_tools import resize_with_pad  # noqa: E402
from b1k.policies import policy_config as _policy_config  # noqa: E402
from b1k.policies.pi_behavior_policy import PiBehaviorPolicy  # noqa: E402


class _Policy(PiBehaviorPolicy):
    """PiBehaviorPolicy whose inpainting path feeds our input format (image/state keys) through the same transforms."""

    def infer(self, obs, *, noise=None, initial_actions=None):
        if initial_actions is None:
            return super().infer(obs, noise=noise)
        norm = self._input_transform({**obs, "actions": np.asarray(initial_actions, np.float32).copy()})["actions"]
        sk = dict(self._sample_kwargs); self._sample_kwargs = {**sk, "initial_actions": jnp.asarray(norm)[None]}
        try:
            return super().infer(obs, noise=noise)
        finally:
            self._sample_kwargs = sk


def load_policy(run_ckpt_dir, num_steps=20, train_config=None):
    from .config import make_config
    cfg = train_config or make_config()
    p = _policy_config.create_trained_policy(cfg, run_ckpt_dir, sample_kwargs={"num_steps": num_steps})
    return _Policy(p._model, transforms=[p._input_transform], output_transforms=[p._output_transform],
                   sample_kwargs={"num_steps": num_steps}, metadata=cfg.policy_metadata), cfg


class Pi05XarmPolicy:
    def __init__(self, ckpt_dir, num_steps=20, execute=26, keep=4, history_len=3, votes_to_promote=2, inpaint=True, stage_voting=True):
        self.policy, self.cfg = load_policy(ckpt_dir, num_steps)
        self.execute, self.keep, self.inpaint, self.voting = execute, keep, inpaint, stage_voting
        self.history_len, self.votes = history_len, votes_to_promote
        self.L = self.cfg.model.action_horizon; self.H = execute
        self.task_id = 0; self.reset()

    def reset(self):
        self.stage = 0; self.hist = deque(maxlen=self.history_len); self.q = deque(); self.next_initial = None; self.last = {}

    def set_task(self, skill):
        self.task_id = SKILLS.index(skill) if isinstance(skill, str) else int(skill); self.reset()

    def model_input(self, images, state):
        return {"image": {key: resize_with_pad(np.asarray(images[f"observation.images.{cam}"]), IMAGE_SIZE, IMAGE_SIZE) for cam, key in CAMERAS},
                "image_mask": {key: np.True_ for _, key in CAMERAS}, "state": np.asarray(state, np.float32),
                "tokenized_prompt": np.array([self.task_id, self.stage], np.int32), "tokenized_prompt_mask": np.array([True, True]),
                "subtask_state": np.int32(self.stage)}

    def predict_chunk(self, images, state, initial_actions=None):
        t0 = time.perf_counter()
        out = self.policy.infer(self.model_input(images, state), initial_actions=initial_actions)
        a = np.asarray(out["actions"])[:, :16]; logits = np.asarray(out["subtask_logits"])
        self.last = {"ms": (time.perf_counter() - t0) * 1e3, "predicted_stage": int(np.argmax(logits)), "stage_in": self.stage}
        return a, logits

    def _vote(self, logits):
        mx = NUM_STAGES[self.task_id] - 1; p = min(int(np.argmax(logits)), mx); self.hist.append(p)
        if len(self.hist) == self.history_len and self.stage + 1 <= mx:
            nxt = self.stage + 1
            if sum(x == nxt for x in self.hist) >= self.votes or all(x == nxt + 1 for x in self.hist):
                self.stage = nxt; self.hist.clear()
            elif all(x == self.stage - 1 for x in self.hist) and self.stage > 0:
                self.stage -= 1; self.hist.clear()

    def act(self, images, state):
        if not self.q:
            init = self.next_initial if self.inpaint else None
            a, logits = self.predict_chunk(images, state, init)
            self.next_initial = a[self.execute:self.execute + self.keep].copy() if len(a) >= self.execute + self.keep else None
            self.q.extend(a[: self.execute])
            if self.voting:
                self._vote(logits)
        return self.q.popleft()



class OpenpiXarmPolicy:
    """Arm B inference: plain openpi Policy, text prompt per skill, synchronous chunk execution (predict 30, execute 26,
    re-predict). openpi's sampler has no inpainting, and there are no stages. Same interface as Pi05XarmPolicy."""

    def __init__(self, ckpt_dir, num_steps=10, execute=26, **_):
        from . import openpi_plain as OP
        from openpi.policies import policy_config as _pc
        self.cfg = OP.make_config(); self.prompts = OP.PROMPTS
        self.policy = _pc.create_trained_policy(self.cfg, ckpt_dir, sample_kwargs={"num_steps": num_steps})
        self.execute = execute; self.keep = 0; self.inpaint = False; self.voting = False
        self.task_id = 0; self.reset()

    def reset(self):
        self.stage = 0; self.q = deque(); self.last = {}

    def set_task(self, skill):
        self.task_id = SKILLS.index(skill) if isinstance(skill, str) else int(skill); self.reset()

    def predict_chunk(self, images, state, initial_actions=None):
        t0 = time.perf_counter()
        obs = {"image": {key: resize_with_pad(np.asarray(images[f"observation.images.{cam}"]), IMAGE_SIZE, IMAGE_SIZE) for cam, key in CAMERAS},
               "image_mask": {key: np.True_ for _, key in CAMERAS}, "state": np.asarray(state, np.float32),
               "prompt": self.prompts[self.task_id]}
        a = np.asarray(self.policy.infer(obs)["actions"])[:, :16]
        self.last = {"ms": (time.perf_counter() - t0) * 1e3}
        return a, None

    def act(self, images, state):
        if not self.q:
            a, _ = self.predict_chunk(images, state); self.q.extend(a[: self.execute])
        return self.q.popleft()


def make_policy(ckpt_dir, **kw):
    """PI05_MODE=openpi -> OpenpiXarmPolicy (arm B), else Pi05XarmPolicy (RLC recipe, arms A and C)."""
    return OpenpiXarmPolicy(ckpt_dir, **kw) if os.environ.get("PI05_MODE", "") == "openpi" else Pi05XarmPolicy(ckpt_dir, **kw)
