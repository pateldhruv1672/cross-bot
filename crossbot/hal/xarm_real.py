"""Both real xArm-7 arms through the UFactory Python SDK (xarm-python-sdk).

UNTESTED ON HARDWARE as of 2026-11-11 (written away from the lab). Defaults are read-only: no motion unless
enable_motion=True AND the environment variable CROSSBOT_ALLOW_REAL_MOTION=1 is set by the operator at the bench.
Control: the runner sends safety-filtered joint targets at the control rate (15 Hz); a servo thread interpolates
towards them at servo_hz with set_servo_angle_j (mode 1), never faster than max_vel. The xarm-teleop scripts that
already run on these arms use mode 1 with set_servo_cartesian; this uses the joint-space variant of the same mode.
IPs from xarm-teleop: left 192.168.1.220, right 192.168.1.241.
"""
from __future__ import annotations
import os, threading, time
from typing import Dict, Optional
import numpy as np
from .contract import ARMS, gripper_norm_from_real, gripper_real_from_norm, xarm_tcp_to_T, XARM7_MAX_VEL_RAD_S


def _ok(res, label):
    code, val = (res[0], res[1]) if isinstance(res, (list, tuple)) and len(res) >= 2 else (res, None)
    if code != 0:
        raise RuntimeError(f"{label} failed with code {code}")
    return val


class XArmBimanual:
    def __init__(self, ips: Dict[str, str], T_world_base: Dict[str, np.ndarray], enable_motion: bool = False, servo_hz: float = 100.0,
                 max_vel_rad_s: float = 0.6, gripper_speed: int = 1500):
        if enable_motion and os.environ.get("CROSSBOT_ALLOW_REAL_MOTION") != "1":
            raise PermissionError("real motion needs enable_motion=True and CROSSBOT_ALLOW_REAL_MOTION=1 set at the bench")
        from xarm.wrapper import XArmAPI
        self.enable_motion, self.servo_hz = enable_motion, servo_hz
        self.max_vel = min(max_vel_rad_s, XARM7_MAX_VEL_RAD_S); self.gripper_speed = gripper_speed
        self.T_world_base = {a: np.asarray(T, float) for a, T in T_world_base.items()}
        self.api = {}
        for a, ip in ips.items():
            api = XArmAPI(ip, is_radian=True)
            if not api.connected:
                raise ConnectionError(f"xArm {a} at {ip} not reachable")
            self.api[a] = api
        self.info = {a: {"ip": ips[a], "version": getattr(api, "version", None), "tcp_offset": list(getattr(api, "tcp_offset", []) or [])} for a, api in self.api.items()}
        self._target: Dict[str, Optional[np.ndarray]] = {a: None for a in self.api}
        self._sent: Dict[str, Optional[np.ndarray]] = {a: None for a in self.api}
        self._grip_sent: Dict[str, Optional[float]] = {a: None for a in self.api}
        self._lock = threading.Lock(); self._stop = threading.Event(); self._thread = None
        if enable_motion:
            for api in self.api.values():
                api.clean_warn(); api.clean_error(); api.motion_enable(enable=True); api.set_mode(1); api.set_state(0)
                try:
                    api.set_gripper_enable(True); api.set_gripper_mode(0)
                except Exception:
                    pass
            self._thread = threading.Thread(target=self._servo_loop, daemon=True); self._thread.start()

    def read_state(self):
        out = {}
        for a, api in self.api.items():
            q = np.asarray(_ok(api.get_servo_angle(is_radian=True), f"{a} get_servo_angle")[:7], float)
            T = xarm_tcp_to_T(_ok(api.get_position(is_radian=False), f"{a} get_position"))
            try:
                graw = float(_ok(api.get_gripper_position(), f"{a} get_gripper_position"))
            except Exception:
                graw = float("nan")
            Tw = self.T_world_base[a] @ T
            out[a] = {"q": q, "gripper": gripper_norm_from_real(graw) if np.isfinite(graw) else 0.0, "gripper_raw": graw, "t": time.time(),
                      "tcp_T_base": T, "tcp_world": Tw[:3, 3], "error_code": int(api.error_code or 0), "warn_code": int(api.warn_code or 0)}
        return out

    def send(self, cmd):
        if not self.enable_motion:
            return
        with self._lock:
            for a, c in cmd.items():
                self._target[a] = np.asarray(c["q"], float)
                g = gripper_real_from_norm(c["gripper"])
                if self._grip_sent[a] is None or abs(g - self._grip_sent[a]) > 10:
                    self.api[a].set_gripper_position(g, wait=False, speed=self.gripper_speed); self._grip_sent[a] = g

    def hold(self):
        with self._lock:
            for a in self._target:
                self._target[a] = None

    def _servo_loop(self):
        dt = 1.0 / self.servo_hz
        while not self._stop.is_set():
            t0 = time.time()
            with self._lock:
                targets = dict(self._target)
            for a, tgt in targets.items():
                if tgt is None:
                    self._sent[a] = None; continue
                if self._sent[a] is None:
                    self._sent[a] = np.asarray(_ok(self.api[a].get_servo_angle(is_radian=True), "get_servo_angle")[:7], float)
                step = np.clip(tgt - self._sent[a], -self.max_vel * dt, self.max_vel * dt)
                self._sent[a] = self._sent[a] + step
                self.api[a].set_servo_angle_j(self._sent[a].tolist(), is_radian=True)
            time.sleep(max(0.0, dt - (time.time() - t0)))

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        for api in self.api.values():
            try:
                if self.enable_motion:
                    api.set_mode(0); api.set_state(0)
            finally:
                api.disconnect()
