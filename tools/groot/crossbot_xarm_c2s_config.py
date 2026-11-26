"""DRAFT GR00T N1.7 modality config: Cross-Bot xArm-7 bimanual, skill "pick cup and place under outlet" (left arm acts).
Dataset: GR00T LeRobot v2 conversion of dhruv1672/crossbot-coffee-serving-100-skills@b5a6b5f (state/action float32[16] =
[left q1..q7, left gripper, right q1..q7, right gripper], q in rad, 15 fps). Prepared 2026-11-26, CPU only, not trained.
Arm actions RELATIVE to the measured joint state at the chunk start (a[t+k]-q[t], k=0..15, computed once per chunk by GR00T);
grippers ABSOLUTE. The right arm is observed (state) but not commanded in this skill; the rollout adapter holds its last target.
Stats: run gr00t/data/stats.py on the TRAIN dataset directory only (held-out runs live in separate directories)."""
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

xarm_c2s_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["bird_eye", "left_wrist", "right_wrist"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=["left_arm", "left_gripper", "right_arm", "right_gripper"]),
    "action": ModalityConfig(
        delta_indices=list(range(0, 16)),
        modality_keys=["left_arm", "left_gripper"],
        action_configs=[
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT, state_key="left_arm"),
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
        ],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}
register_modality_config(xarm_c2s_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
