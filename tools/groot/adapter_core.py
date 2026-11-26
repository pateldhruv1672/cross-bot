"""GR00T N1.7 xArm cup-to-spout rollout adapter: the observation/action contract between the Isaac rollout recorder
(tools/eval/policy_client.py, tools/eval/northstar/harness.py) and a GR00T policy trained with
tools/groot/crossbot_xarm_c2s_config.py. Pure numpy; no model, torch or GR00T import, so it can be tested anywhere.

Observation (one 15 Hz recorder frame, exactly what the client sends):
  images  {"observation.images.bird_eye" | "...left_wrist" | "...right_wrist": uint8 (480, 848, 3)} RGB, as recorded.
          The recorder's camera latency (images 1-2 frames behind the joint state) is NOT compensated: the training
          videos carry the same latency, so the policy sees the same pairing it was trained on.
  state   16 floats [left q1..q7 (rad), left gripper (0 open .. 1 closed), right q1..q7, right gripper], measured.
  task    the skill instruction string sent with {"op": "start"}.
GR00T input (Gr00tPolicy.get_action, batch 1, one frame):
  video    {"bird_eye", "left_wrist", "right_wrist"}: uint8 (1, 1, 480, 848, 3)
  state    {"left_arm": state[0:7], "left_gripper": state[7:8], "right_arm": state[8:15], "right_gripper": state[15:16]}
           float32 (1, 1, D)
  language {"annotation.human.task_description": [[task]]}
GR00T output: {"left_arm": (1, 16, 7), "left_gripper": (1, 16, 1)} ALREADY ABSOLUTE. Gr00tPolicy decodes the RELATIVE
NON_EEF left-arm prediction by adding the measured left-arm state of the observation it was given (a[t+k] = d[t+k] + q[t]);
the gripper group is ABSOLUTE. The adapter therefore adds nothing (no second state addition and none of the ACT
delta decoding in tools/eval/act_delta.py).
Command (16 floats, the client's TARGET format): [left arm abs (7), left gripper abs, right arm held (7), right gripper held].
The right arm is not commanded by this skill: it is held at the right-arm/gripper values latched from the first
observation after {"op": "start"} (the dataset's right-arm command is constant during this skill).
Chunking: step k of a decoded chunk is the target for the k-th following client tick (training pairs observation t with
the target reached at t+1, k = 0..15). The first `execution_horizon` steps are executed, then the policy is queried again
with the then-current observation. The client interpolates every target over 8 physics substeps (120 Hz) to the next
15 Hz frame; the adapter does not interpolate.
"""
import numpy as np

CAMS = ("bird_eye", "left_wrist", "right_wrist")
DATASET_IMAGE_KEY = {c: f"observation.images.{c}" for c in CAMS}
STATE_GROUPS = {"left_arm": (0, 7), "left_gripper": (7, 8), "right_arm": (8, 15), "right_gripper": (15, 16)}
ACTION_GROUPS = {"left_arm": (0, 7), "left_gripper": (7, 8)}          # commanded by the policy (absolute after decode)
HELD = (8, 16)                                                       # right arm + right gripper held
LANG_KEY = "annotation.human.task_description"
TASK = "pick up the cup from the table and place it under the coffee outlet"
IMG_SHAPE = (480, 848, 3)
HORIZON = 16


def decode_images(images):
    """Client message images {dataset_key: [bytes, [H, W, 3]]} -> {cam: uint8 (H, W, 3)}."""
    out = {}
    for c in CAMS:
        b, shp = images[DATASET_IMAGE_KEY[c]]
        a = np.frombuffer(b, np.uint8).reshape(shp)
        if tuple(a.shape) != IMG_SHAPE:
            raise ValueError(f"camera {c}: shape {tuple(a.shape)} != training {IMG_SHAPE}")
        out[c] = a
    return out


def to_groot_obs(cam_images, state16, task):
    s = np.asarray(state16, np.float32).reshape(16)
    return {"video": {c: np.ascontiguousarray(cam_images[c])[None, None] for c in CAMS},
            "state": {g: s[a:b][None, None].copy() for g, (a, b) in STATE_GROUPS.items()},
            "language": {LANG_KEY: [[task]]}}


def chunk_to_commands(decoded, held8):
    """decoded {"left_arm": (1|-, 16, 7), "left_gripper": (1|-, 16, 1)} absolute -> (16, 16) commands."""
    la = np.asarray(decoded["left_arm"], np.float64).reshape(-1, 7)
    lg = np.asarray(decoded["left_gripper"], np.float64).reshape(-1, 1)
    if la.shape[0] != lg.shape[0]:
        raise ValueError("left_arm and left_gripper horizons differ")
    held8 = np.asarray(held8, np.float64).reshape(8)
    return np.concatenate([la, lg, np.repeat(held8[None], la.shape[0], 0)], axis=1)


class ChunkQueue:
    """Per-skill action queue: refill from the policy when empty, execute `execution_horizon` steps per chunk."""
    def __init__(self, execution_horizon=8):
        if not 1 <= execution_horizon <= HORIZON:
            raise ValueError("execution_horizon must be 1..16")
        self.h = execution_horizon; self.reset()

    def reset(self):
        self.q = []; self.held = None; self.chunks = 0

    def next(self, state16, infer):
        """infer(state16) -> decoded absolute chunk dict. Returns one 16-D command."""
        s = np.asarray(state16, np.float64).reshape(16)
        if self.held is None:
            self.held = s[HELD[0]:HELD[1]].copy()
        if not self.q:
            cmds = chunk_to_commands(infer(s), self.held)
            self.q = list(cmds[: self.h]); self.chunks += 1
        return self.q.pop(0)
