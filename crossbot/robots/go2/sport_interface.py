"""Unitree Go2 STOCK locomotion interface (hardware path) and the command shaping above it.

The physical Go2 walks with the controller Unitree ships on the robot. Cross-Bot never replaces, retrains or
changes it (user decision 2026-11-12 01:52). Everything above locomotion talks to it through the high-level sport
velocity command ``Move(vx, vy, vyaw)``; this module describes that interface and the shaping our stack applies
before a command reaches it. It contains no transport and cannot move a robot: sending is done by the user's
go2_robot_sdk driver, and any physical motion needs the user's approval for that run.

Sources (checked 2026-11-12):
  * Unitree, "Motion Services Interface V2.0" (Go2 Edu, software >= V1.1.6) and "High-Level Motion Service
    Interface" (< V1.1.6): https://support.unitree.com/home/en/developer/Motion_Services_Interface_V2.0 and
    .../sports_services. Move ranges vx [-2.5, 3.8] m/s, vy [-1.0, 1.0] m/s, vyaw [-4, 4] rad/s in the body frame.
    V2.0 notes: the motion controller does not filter Move commands, the latest Move is held for 1 s, so filter
    before sending and send Move(0, 0, 0) or StopMove() when done. Damp() is the highest-priority soft e-stop.
  * unitree_sdk2 include/unitree/robot/go2/sport/sport_client.hpp (SportClient method list).
  * The user's driver go2_robot_sdk (Spark ~/Dhruv/sparky/ros2_ws/src/go2_robot_sdk, github.com/pateldhruv1672/go2_ros
    ca39e50, derived from the RoboVerse go2_ros2_sdk): /cmd_vel -> WebRtcAdapter.send_movement_command ->
    api_id 1008 {"x","y","z"} on topic rt/api/sport/request over WebRTC (conn_type 'cyclonedds' also exists).
    Shaping replicated in :func:`go2_robot_sdk_move`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

# Unitree sport API ids (go2_robot_sdk ROBOT_CMD, same ids as unitree_sdk2 SportClient)
SPORT_API = {"Damp": 1001, "BalanceStand": 1002, "StopMove": 1003, "StandUp": 1004, "StandDown": 1005,
             "RecoveryStand": 1006, "Euler": 1007, "Move": 1008, "SpeedLevel": 1015}
SPORT_MOVE_API_ID = SPORT_API["Move"]
SPORT_STOP_MOVE_API_ID = SPORT_API["StopMove"]
SPORT_DAMP_API_ID = SPORT_API["Damp"]
SPORT_REQUEST_TOPIC = "rt/api/sport/request"          # DDS / WebRTC topic name; ROS 2 (unitree_ros2): /api/sport/request
SPORT_STATE_TOPIC = "rt/sportmodestate"               # unitree_go/msg/SportModeState; ROS 2: /sportmodestate

# Official Move ranges (Unitree docs above). These are interface limits, not safe operating speeds.
STOCK_MOVE_LIMITS = {"vx": (-2.5, 3.8), "vy": (-1.0, 1.0), "wz": (-4.0, 4.0)}
STOCK_MOVE_HOLD_S = 1.0                               # latest Move is kept for 1 s (V2.0 docs)

CONTROLLER_PROVENANCE = {
    "controller": "Unitree stock onboard Sport-mode locomotion controller (proprietary, shipped on the robot)",
    "modified_by_crossbot": False,
    "retraining": "not allowed (user 2026-11-12 01:52)",
    "interface": "SportClient.Move(vx, vy, vyaw), api_id 1008",
    "model_and_firmware": "unknown: Go2 variant (Air/Pro/EDU) and software version not recorded in the repo; the official "
                          "SDK docs cover Go2 Edu, the user's driver talks WebRTC (also used on Air/Pro)",
}


@dataclass(frozen=True)
class VelocityCommand:
    """Body-frame velocity command: the three numbers of the stock ``SportClient.Move(vx, vy, vyaw)``.

    vx forward m/s, vy left m/s, wz yaw rate rad/s (counter-clockwise positive), base yaw frame (REP 103).
    """

    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0

    @classmethod
    def from_twist(cls, linear_x: float, linear_y: float, angular_z: float) -> "VelocityCommand":
        """From geometry_msgs/Twist on /cmd_vel."""
        return cls(float(linear_x), float(linear_y), float(angular_z))

    def clamped(self, ranges: Mapping[str, Sequence[float]]) -> "VelocityCommand":
        def clip(v: float, r: Sequence[float]) -> float:
            if not math.isfinite(v):
                return 0.0
            return float(min(max(v, r[0]), r[1]))

        return VelocityCommand(clip(self.vx, ranges["vx"]), clip(self.vy, ranges["vy"]), clip(self.wz, ranges["wz"]))

    def as_array(self):
        import numpy as np

        return np.array([self.vx, self.vy, self.wz], dtype=np.float64)

    def to_sport_request(self) -> dict:
        """Request body for the stock controller: api_id 1008, parameter JSON {"x": vx, "y": vy, "z": vyaw}."""
        return {"api_id": SPORT_MOVE_API_ID, "parameter": json.dumps({"x": self.vx, "y": self.vy, "z": self.wz})}


def stock_move_issues(cmd: VelocityCommand) -> list[str]:
    """Why a command is outside the officially documented Move ranges (empty list = inside)."""
    out = []
    for axis, value in (("vx", cmd.vx), ("vy", cmd.vy), ("wz", cmd.wz)):
        lo, hi = STOCK_MOVE_LIMITS[axis]
        if not math.isfinite(value):
            out.append(f"{axis} is not finite")
        elif not lo <= value <= hi:
            out.append(f"{axis}={value} outside documented Move range [{lo}, {hi}]")
    return out


@dataclass(frozen=True)
class DriverParams:
    """go2_robot_sdk velocity shaping parameters (WebRtcAdapter.send_movement_command)."""

    linear_gain: float
    angular_gain: float
    min_linear_x: float
    min_angular_z: float
    max_linear_x: float
    max_angular_z: float
    axis_mode: str = "standard"            # or "swap_xy"
    invert_linear_x: bool = False
    invert_linear_y: bool = False
    invert_angular_z: bool = False
    source: str = ""


# Values as found in the user's driver (ca39e50). Which one is live depends on the launch file used on the robot.
DRIVER_PARAMS = {
    "robot_launch": DriverParams(1.0, 1.0, 0.08, 0.18, 0.75, 0.90,
                                 source="launch/robot.launch.py navigation driver parameters"),
    "node_defaults": DriverParams(4.0, 0.8, 0.22, 0.12, 0.40, 0.80,
                                  source="presentation/go2_driver_node.py declare_parameter defaults"),
}


def _axis(value: float, gain: float, minimum: float, maximum: float) -> float:
    # replica of WebRtcAdapter._apply_axis_gain
    if value == 0.0:
        return 0.0
    sign = 1.0 if value > 0.0 else -1.0
    scaled = abs(value) * gain
    if minimum > 0.0:
        scaled = max(scaled, minimum)
    if maximum > 0.0:
        scaled = min(scaled, maximum)
    return sign * scaled


def go2_robot_sdk_move(twist: VelocityCommand, p: DriverParams) -> VelocityCommand:
    """The Move(x, y, z) the user's go2_robot_sdk driver sends for a /cmd_vel twist (rounded to 0.01 like the driver).

    Note the driver behaviour this reproduces: any non-zero component is raised to its minimum (a dead-band boost,
    e.g. 0.01 rad/s becomes 0.18 rad/s with robot_launch), y uses max_linear_x as its cap and no minimum in
    'standard' mode, and zero stays exactly zero.
    """
    sx, sy = (twist.vy, twist.vx) if p.axis_mode == "swap_xy" else (twist.vx, twist.vy)
    ax = -sx if p.invert_linear_x else sx
    ay = -sy if p.invert_linear_y else sy
    az = -twist.wz if p.invert_angular_z else twist.wz
    y_min = p.min_linear_x if p.axis_mode == "swap_xy" else 0.0
    x = _axis(ax, p.linear_gain, p.min_linear_x, p.max_linear_x)
    y = _axis(ay, p.linear_gain, y_min, p.max_linear_x)
    z = _axis(az, p.angular_gain, p.min_angular_z, p.max_angular_z)
    return VelocityCommand(round(x, 2), round(y, 2), round(z, 2))


@dataclass
class CommandShaper:
    """Navigation-side shaping above the stock controller: clamp to configured caps, then limit acceleration.

    Unitree recommends filtering because the stock motion controller does not filter Move. This never touches the
    controller itself. Caps default to the Cross-Bot navigation profile, well inside the documented Move ranges.
    """

    caps: Mapping[str, Sequence[float]] = field(default_factory=lambda: {"vx": (-0.30, 0.60), "vy": (-0.30, 0.30),
                                                                           "wz": (-1.0, 1.0)})
    max_accel: Mapping[str, float] = field(default_factory=lambda: {"vx": 1.0, "vy": 1.0, "wz": 2.0})  # per second
    last: VelocityCommand = field(default_factory=VelocityCommand)

    def __post_init__(self):
        for axis, (lo, hi) in self.caps.items():
            slo, shi = STOCK_MOVE_LIMITS[axis]
            if lo < slo or hi > shi:
                raise ValueError(f"cap for {axis} exceeds the documented Move range")

    def step(self, target: VelocityCommand, dt: float) -> VelocityCommand:
        t = target.clamped(self.caps)
        def lim(axis, cur, want):
            d = self.max_accel[axis] * max(dt, 0.0)
            return min(max(want, cur - d), cur + d)
        self.last = VelocityCommand(lim("vx", self.last.vx, t.vx), lim("vy", self.last.vy, t.vy), lim("wz", self.last.wz, t.wz))
        return self.last
