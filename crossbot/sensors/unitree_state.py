"""Simulator state -> Unitree LowState / SportModeState / IMUState exactly as the real robots publish them.

Pure Python/NumPy: builds plain dicts with the unitree_ros2 message field names, computes the CRC the Unitree SDKs
check, and (optionally) fills rosidl message objects built from unitree_ros2 (crossbot/sensors/build_unitree_msgs.sh).

Conventions (sources):
* IMUState.quaternion is w,x,y,z; gyroscope rad/s and accelerometer m/s^2 (specific force, +g up at rest) in the IMU
  frame; rpy from the quaternion (unitree_mujoco simulate/src/unitree_sdk2_bridge.h does the same).
* motor_state index = actuator order of unitree_mujoco unitree_robots/<robot>/*.xml (configs/robots/*_sensors.yaml).
* CRC: Crc32Core over the little-endian packed struct minus the crc word (unitree_sdk2_python utils/crc.py pack
  formats, reproduced below; the bitwise reference is CRC._crc_py). Wrong CRCs make unitree_sdk2 G1 examples drop
  the message ("CRC Error").
"""
from __future__ import annotations

import math
import struct
from typing import Dict, List, Optional, Sequence

import numpy as np

# unitree_sdk2_python/unitree_sdk2py/utils/crc.py (4-byte aligned, little-endian)
PACK_GO_LOWSTATE = "<4B4IH2x" + "13fb3x" + "B3x7fb3x3I" * 20 + "4BiH4b15H" + "8hI41B3xf2b2x2f4h2I"  # 1180 bytes
PACK_HG_LOWSTATE = "<2I2B2xI" + "13fh2x" + "B3x4f2hf7I" * 35 + "40B5I"  # 2092 bytes
POLY = 0x04C11DB7


def _make_table():
    t = []
    for b in range(256):
        c = b << 24
        for _ in range(8):
            c = ((c << 1) ^ POLY) & 0xFFFFFFFF if c & 0x80000000 else (c << 1) & 0xFFFFFFFF
        t.append(c)
    return t


_TABLE = _make_table()


def crc32_core(words: Sequence[int]) -> int:
    """Unitree Crc32Core. Equivalent to MSB-first CRC-32 (poly 0x04C11DB7, init 0xFFFFFFFF, no reflection, no xorout)
    over each 32-bit word fed most-significant byte first (proof: the reference shifts, then XORs the polynomial if
    the old top bit and the data bit differ)."""
    crc = 0xFFFFFFFF
    for w in words:
        for sh in (24, 16, 8, 0):
            crc = ((crc << 8) & 0xFFFFFFFF) ^ _TABLE[((crc >> 24) ^ (w >> sh)) & 0xFF]
    return crc


def crc32_core_reference(words: Sequence[int]) -> int:
    """Bit-by-bit transcription of unitree_sdk2_python CRC._crc_py (used by the tests)."""
    crc = 0xFFFFFFFF
    for current in words:
        bit = 1 << 31
        for _ in range(32):
            if crc & 0x80000000:
                crc = ((crc << 1) & 0xFFFFFFFF) ^ POLY
            else:
                crc = (crc << 1) & 0xFFFFFFFF
            if current & bit:
                crc ^= POLY
            bit >>= 1
    return crc


def _words(packed: bytes) -> List[int]:
    n = (len(packed) >> 2) - 1
    return list(struct.unpack("<%dI" % n, packed[: 4 * n]))


def quat_wxyz_to_rpy(q: Sequence[float]) -> List[float]:
    w, x, y, z = (float(v) for v in q)
    return [math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
            math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))]


def imu_state(quat_wxyz, gyro, accel, temperature: int = 40) -> Dict:
    q = np.asarray(quat_wxyz, float)
    q = q / np.linalg.norm(q)
    return {"quaternion": [float(v) for v in q], "gyroscope": [float(v) for v in gyro],
            "accelerometer": [float(v) for v in accel], "rpy": quat_wxyz_to_rpy(q), "temperature": int(temperature)}


def _motor_go(q=0.0, dq=0.0, tau=0.0) -> Dict:
    return {"mode": 1, "q": float(q), "dq": float(dq), "ddq": 0.0, "tau_est": float(tau), "q_raw": 0.0, "dq_raw": 0.0,
            "ddq_raw": 0.0, "temperature": 30, "lost": 0, "reserve": [0, 0]}


def _motor_hg(q=0.0, dq=0.0, tau=0.0) -> Dict:
    return {"mode": 1, "q": float(q), "dq": float(dq), "ddq": 0.0, "tau_est": float(tau), "temperature": [30, 30],
            "vol": 0.0, "sensor": [0, 0], "motorstate": 0, "reserve": [0, 0, 0, 0]}


def go2_lowstate(q, dq, tau, imu: Dict, foot_force_counts, tick: int) -> Dict:
    """q/dq/tau in Go2 motor order (FR_hip..RL_calf, 12); foot_force_counts FR,FL,RR,RL as int16 raw counts."""
    motors = [_motor_go(q[i], dq[i], tau[i]) if i < 12 else _motor_go() for i in range(20)]
    ff = [int(np.clip(round(v), -32768, 32767)) for v in foot_force_counts]
    msg = {"head": [0xFE, 0xEF], "level_flag": 0, "frame_reserve": 0, "sn": [0, 0], "version": [0, 0], "bandwidth": 0,
           "imu_state": imu, "motor_state": motors,
           "bms_state": {"version_high": 0, "version_low": 0, "status": 0, "soc": 100, "current": 0, "cycle": 0,
                         "bq_ntc": [25, 25], "mcu_ntc": [25, 25], "cell_vol": [0] * 15},
           "foot_force": ff, "foot_force_est": ff, "tick": int(tick) & 0xFFFFFFFF, "wireless_remote": [0] * 40,
           "bit_flag": 0, "adc_reel": 0.0, "temperature_ntc1": 25, "temperature_ntc2": 25, "power_v": 28.8,
           "power_a": 0.0, "fan_frequency": [0, 0, 0, 0], "reserve": 0, "crc": 0}
    msg["crc"] = crc_go_lowstate(msg)
    return msg


def g1_lowstate(q, dq, tau, imu: Dict, tick: int, mode_machine: int = 5) -> Dict:
    """q/dq/tau in G1 motor order (29); imu = pelvis IMU. mode_machine 5 = 29-DoF G1 per unitree_mujoco bridge."""
    motors = [_motor_hg(q[i], dq[i], tau[i]) if i < len(q) else _motor_hg() for i in range(35)]
    msg = {"version": [0, 0], "mode_pr": 0, "mode_machine": int(mode_machine), "tick": int(tick) & 0xFFFFFFFF,
           "imu_state": imu, "motor_state": motors, "wireless_remote": [0] * 40, "reserve": [0, 0, 0, 0], "crc": 0}
    msg["crc"] = crc_hg_lowstate(msg)
    return msg


def sport_mode_state(t_s: float, imu: Dict, position, velocity, yaw_speed: float, foot_force_counts,
                     body_height: float, foot_pos_body=None, foot_vel_body=None) -> Dict:
    sec = int(t_s)
    return {"stamp": {"sec": sec, "nanosec": int((t_s - sec) * 1e9) % 1000000000}, "error_code": 0, "imu_state": imu,
            "mode": 1, "progress": 0.0, "gait_type": 1, "foot_raise_height": 0.08,
            "position": [float(v) for v in position], "body_height": float(body_height),
            "velocity": [float(v) for v in velocity], "yaw_speed": float(yaw_speed), "range_obstacle": [0.0] * 4,
            "foot_force": [int(np.clip(round(v), -32768, 32767)) for v in foot_force_counts],
            "foot_position_body": [float(v) for v in (foot_pos_body if foot_pos_body is not None else [0.0] * 12)],
            "foot_speed_body": [float(v) for v in (foot_vel_body if foot_vel_body is not None else [0.0] * 12)]}


def _flat_go(m: Dict) -> List:
    o = list(m["head"]) + [m["level_flag"], m["frame_reserve"]] + list(m["sn"]) + list(m["version"]) + [m["bandwidth"]]
    i = m["imu_state"]
    o += list(i["quaternion"]) + list(i["gyroscope"]) + list(i["accelerometer"]) + list(i["rpy"]) + [i["temperature"]]
    for s in m["motor_state"]:
        o += [s["mode"], s["q"], s["dq"], s["ddq"], s["tau_est"], s["q_raw"], s["dq_raw"], s["ddq_raw"],
              s["temperature"], s["lost"]] + list(s["reserve"])
    b = m["bms_state"]
    o += [b["version_high"], b["version_low"], b["status"], b["soc"], b["current"], b["cycle"]] + list(b["bq_ntc"]) \
        + list(b["mcu_ntc"]) + list(b["cell_vol"])
    o += list(m["foot_force"]) + list(m["foot_force_est"]) + [m["tick"]] + list(m["wireless_remote"]) \
        + [m["bit_flag"], m["adc_reel"], m["temperature_ntc1"], m["temperature_ntc2"], m["power_v"], m["power_a"]] \
        + list(m["fan_frequency"]) + [m["reserve"], m["crc"]]
    return o


def _flat_hg(m: Dict) -> List:
    o = list(m["version"]) + [m["mode_pr"], m["mode_machine"], m["tick"]]
    i = m["imu_state"]
    o += list(i["quaternion"]) + list(i["gyroscope"]) + list(i["accelerometer"]) + list(i["rpy"]) + [i["temperature"]]
    for s in m["motor_state"]:
        o += [s["mode"], s["q"], s["dq"], s["ddq"], s["tau_est"]] + list(s["temperature"]) + [s["vol"]] \
            + list(s["sensor"]) + [s["motorstate"]] + list(s["reserve"])
    o += list(m["wireless_remote"]) + list(m["reserve"]) + [m["crc"]]
    return o


def crc_go_lowstate(m: Dict) -> int:
    return crc32_core(_words(struct.pack(PACK_GO_LOWSTATE, *_flat_go(m))))


def crc_hg_lowstate(m: Dict) -> int:
    return crc32_core(_words(struct.pack(PACK_HG_LOWSTATE, *_flat_hg(m))))


def fill_msg(msg, data):
    """Copy a nested dict into a rosidl message (unitree_go / unitree_hg / unitree_go SportModeState)."""
    for k, v in data.items():
        cur = getattr(msg, k)
        if isinstance(v, dict):
            fill_msg(cur, v)
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            for sub, d in zip(cur, v):
                fill_msg(sub, d)
        elif isinstance(v, list):
            if isinstance(cur, np.ndarray):
                cur[:] = np.asarray(v, dtype=cur.dtype)
            else:
                setattr(msg, k, type(cur)(v) if not isinstance(cur, list) else list(v))
        else:
            setattr(msg, k, v)
    return msg
