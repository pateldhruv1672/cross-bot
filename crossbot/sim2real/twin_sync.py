"""Real-to-sim: turn a bench calibration into twin placements, so the twin uses MEASURED arm bases and camera
poses instead of photo estimates. Pure numpy (scene.py calls it inside Isaac).

Conventions: calibration poses are OpenCV optical frames (+Z forward, +Y down); USD cameras look along -Z with
+Y up, so R_usd = R_optical @ diag(1, -1, -1) (180 deg about X, the inverse of sim_node's QX). Wrist cameras are
calibrated against the TCP the real controller reports (get_position, with its tcp_offset). The twin parents them
to xarm_gripper_base_link; T_flange_tcp (from the controller's tcp_offset, stored with the calibration) maps between
them. ASSUMPTION to verify on the real arm: the gripper base link coincides with the flange.
"""
from __future__ import annotations
import json, math, os
from typing import Any, Dict, Optional
import numpy as np

WRIST_ARM = {"left_wrist": "left", "right_wrist": "right"}
FLIP = np.diag([1.0, -1.0, -1.0])
SIM_TCP_IN_GRIPPER_BASE = (0.0, 0.0, 0.172)


def quat_wxyz(R: np.ndarray):
    R = np.asarray(R, float); tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1) * 2; return (s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(max(0.0, 1 + R[i, i] - R[j, j] - R[k, k])) * 2
    v = [0.0, 0.0, 0.0]; v[i] = s / 4; v[j] = (R[j, i] + R[i, j]) / s; v[k] = (R[k, i] + R[i, k]) / s
    return ((R[k, j] - R[j, k]) / s, *v)


def tcp_offset_to_T(off_mm_deg) -> np.ndarray:
    from ..hal.contract import xarm_tcp_to_T
    return xarm_tcp_to_T(off_mm_deg)


def calibration_to_twin(cal: Dict[str, Any]) -> Dict[str, Any]:
    out = {"id": cal.get("id", "unnamed"), "arms": {}, "cameras": {}}
    for arm, T in cal.get("T_world_base", {}).items():
        T = np.asarray(T, float); out["arms"][arm] = {"pos": T[:3, 3].tolist(), "quat": quat_wxyz(T[:3, :3])}
    for cam, T in cal.get("T_tcp_cam", {}).items():
        arm = WRIST_ARM[cam]
        if "T_flange_tcp" in cal and arm in cal["T_flange_tcp"]:
            T_gb_tcp = np.asarray(cal["T_flange_tcp"][arm], float)
        else:
            T_gb_tcp = np.eye(4); T_gb_tcp[:3, 3] = SIM_TCP_IN_GRIPPER_BASE
        T_gb_cam = T_gb_tcp @ np.asarray(T, float)
        out["cameras"][cam] = {"parent": f"{arm}/gripper", "pos": T_gb_cam[:3, 3].tolist(), "quat": quat_wxyz(T_gb_cam[:3, :3] @ FLIP), "T_parent_optical": T_gb_cam.tolist()}
    for cam, T in cal.get("T_world_cam", {}).items():
        T = np.asarray(T, float); out["cameras"][cam] = {"parent": "world", "pos": T[:3, 3].tolist(), "quat": quat_wxyz(T[:3, :3] @ FLIP), "T_parent_optical": T.tolist()}
    return out


def load(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path or not os.path.exists(path):
        return None
    return calibration_to_twin(json.load(open(path)))
