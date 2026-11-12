"""Unitree G1 (29 DoF) + BrainCo Revo2: URDF model, arm IK and the whole-body controller. See docs/ROBOT_G1.md."""
from .model import BODY_JOINTS, LEG_JOINTS, WAIST_JOINTS, ARM_JOINTS, UPPER_JOINTS, G1Model, default_model

__all__ = ["BODY_JOINTS", "LEG_JOINTS", "WAIST_JOINTS", "ARM_JOINTS", "UPPER_JOINTS", "G1Model", "default_model"]
