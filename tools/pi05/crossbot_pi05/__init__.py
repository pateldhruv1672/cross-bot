"""pi0.5 fine-tuning for the Cross-Bot xArm-7 coffee skills with the techniques of the 2025 BEHAVIOR Challenge
winner (Larchenko, Zarin, Karnatak, arXiv 2512.06951; code github.com/IliaLarchenko/behavior-1k-solution, Apache-2.0,
openpi/JAX). The model, losses, sampler and checkpointing are the upstream RLC code (package `b1k`, imported from a
local checkout); this package only adapts the data, the task/stage tables and the entry points to our dataset.
See docs/pi05/TECHNIQUES.md for what was kept, adapted or dropped."""
import os, sys, types

SKILLS = ("s1_table_to_outlet", "s2_press_button", "s3_outlet_to_handover", "s4_handover_to_tray")
TASK_TEXTS = ("pick up the cup from the table and place it under the coffee outlet", "press the one cup button",
              "take the cup out from under the outlet and put it on the handover spot on the table",
              "pick up the cup from the handover spot and place it on the tray")
# RLC: stages per task = avg episode length / 900 frames at 30 Hz (one stage per 30 s), clipped to [5, 15].
# Our skills last 13-20 s at 15 Hz, so that rule gives the minimum of 5 stages for every skill.
NUM_STAGES = (5, 5, 5, 5)
FPS = 15
STATE_DIM = ACTION_DIM = 16          # [L q1-7, L grip, R q1-7, R grip]
MODEL_ACTION_DIM = 32                # pi0.5 action width; our 16 dims are zero-padded
ACTION_HORIZON = 30                  # RLC: predict 30, execute 26, keep 4 for inpainting
# delta mask for openpi DeltaActions: arm joints relative to the current state, grippers absolute
DELTA_MASK = tuple([True] * 7 + [False] + [True] * 7 + [False])
CAMERAS = (("bird_eye", "base_0_rgb"), ("left_wrist", "left_wrist_0_rgb"), ("right_wrist", "right_wrist_0_rgb"))
IMAGE_SIZE = 224

_INSTALLED = False


def default_rlc_root():
    return os.environ.get("RLC_ROOT", os.path.expanduser("~/Dhruv/third_party/behavior-1k-solution"))


def install_rlc(rlc_root=None):
    """Put the RLC checkout (b1k + its openpi submodule) on sys.path and replace its BEHAVIOR-1K task tables with ours.
    Must run before b1k.models.pi_behavior is used; the patched names are module globals read at call time."""
    global _INSTALLED
    if _INSTALLED:
        return
    root = rlc_root or default_rlc_root()
    for p in ("src", "openpi/src", "openpi/packages/openpi-client/src"):
        q = os.path.join(root, p)
        if os.path.isdir(q) and q not in sys.path:
            sys.path.insert(0, q)
    # b1k.policies.b1k_policy imports omnigibson only for BEHAVIOR's R1Pro proprioception indices, unused here.
    try:
        import omnigibson.learning.utils.eval_utils  # noqa: F401
    except Exception:
        for name in ("omnigibson", "omnigibson.learning", "omnigibson.learning.utils"):
            sys.modules.setdefault(name, types.ModuleType(name))
        eu = types.ModuleType("omnigibson.learning.utils.eval_utils"); eu.PROPRIOCEPTION_INDICES = {"R1Pro": {}}
        sys.modules["omnigibson.learning.utils.eval_utils"] = eu
    import b1k.models.pi_behavior_config as C
    total = sum(NUM_STAGES)
    offsets = tuple([0] + [sum(NUM_STAGES[:i + 1]) for i in range(len(NUM_STAGES) - 1)])
    for mod_name in ("b1k.models.pi_behavior_config", "b1k.models.pi_behavior", "b1k.transforms", "b1k.shared.eval_b1k_wrapper"):
        try:
            mod = __import__(mod_name, fromlist=["_"])
        except Exception:
            continue
        for k, v in (("TASK_NUM_STAGES", NUM_STAGES), ("TOTAL_TASK_STAGE_EMBEDDINGS", total), ("TASK_STAGE_OFFSETS", offsets)):
            if hasattr(mod, k):
                setattr(mod, k, v)
    assert max(NUM_STAGES) <= C.MAX_NUM_STAGES
    _INSTALLED = True


def stage_of(frame_index, episode_length, task_index):
    """RLC ComputeSubtaskStateFromMeta: split the episode into NUM_STAGES[task] equal parts by time."""
    n = NUM_STAGES[task_index]
    return int(max(0, min(n - 1, int(frame_index / (episode_length / n)))))
