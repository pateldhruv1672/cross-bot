"""Real bimanual xArm bench = XArmBimanual + RealSenseRig + a calibration file.

Calibration JSON (written by crossbot.sim2real.handeye, also applied to the twin):
  {"id": "...", "T_world_base": {"left": 4x4, "right": 4x4}, "T_tcp_cam": {"left_wrist": 4x4, "right_wrist": 4x4},
   "T_world_cam": {"bird_eye": 4x4}, "serials": {"left_wrist": "...", "right_wrist": "...", "bird_eye": "..."}}
Wrist camera pose per frame = T_world_base[arm] @ T_base_tcp(state read right after the frames) @ T_tcp_cam; the
time between image and state is recorded (t_state - t_sensor) so its effect can be measured.
"""
from __future__ import annotations
import json
from typing import Dict
import numpy as np
from .xarm_real import XArmBimanual
from .realsense_real import RealSenseRig

WRIST_ARM = {"left_wrist": "left", "right_wrist": "right"}


class RealBench:
    def __init__(self, ips: Dict[str, str], calibration_path: str, enable_motion: bool = False, fps: int = 15):
        self.cal = json.load(open(calibration_path))
        self.arms = XArmBimanual(ips, {a: np.asarray(T) for a, T in self.cal["T_world_base"].items()}, enable_motion=enable_motion)
        self.cams = RealSenseRig(self.cal["serials"], fps=fps)
        self._last_state = None

    def read_state(self):
        self._last_state = self.arms.read_state(); return self._last_state

    def read_frames(self):
        frames, ts, _ = self.cams.read()
        st = self.arms.read_state(); self._last_state = st
        Tw = {}
        for cam in frames:
            if cam in WRIST_ARM:
                a = WRIST_ARM[cam]
                Tw[cam] = np.asarray(self.cal["T_world_base"][a]) @ st[a]["tcp_T_base"] @ np.asarray(self.cal["T_tcp_cam"][cam])
            else:
                Tw[cam] = np.asarray(self.cal["T_world_cam"][cam])
        return frames, Tw, ts

    def send(self, cmd):
        self.arms.send(cmd)

    def hold(self):
        self.arms.hold()

    def meta(self):
        return {"source": "real", "robot": "xarm7_bimanual", "arms": list(self.arms.api), "calibration_id": self.cal.get("id", "none"),
                "cameras": self.cams.intr, "arm_info": self.arms.info}

    def close(self):
        try:
            self.cams.close()
        finally:
            self.arms.close()
