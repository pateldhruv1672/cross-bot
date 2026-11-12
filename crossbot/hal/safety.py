"""Safety filter shared by the twin and the real bench. Every command passes through it in BOTH, so simulation
exercises the exact logic that guards the hardware. This is the software layer; the xArm controller's own limits
(reduced mode, TCP boundary / fence, collision sensitivity) must also be configured on the real arms.

Per tick, per arm: joint targets clamped to limits minus a margin, step size limited, gripper rate limited.
Whole bench: watchdogs (stale command -> HOLD, stale state -> STOP), robot error -> STOP (latched), measured TCP
outside the workspace or arms closer than min separation -> STOP (latched), operator e-stop (latched).
A latched STOP needs an explicit reset() after a human has looked.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from .contract import XARM7_LIMITS_RAD

OK, HOLD, STOP = "ok", "hold", "stop"


@dataclass
class SafetyConfig:
    limits_rad: np.ndarray = field(default_factory=lambda: XARM7_LIMITS_RAD.copy())
    margin_rad: float = np.radians(5.0)
    max_joint_step_rad: float = 0.035           # per control tick; 0.525 rad/s at 15 Hz (first real runs: lower)
    max_gripper_step: float = 0.15              # normalized units per tick
    workspace_min: Tuple[float, float, float] = (-0.70, -0.45, 0.905)   # world frame, metres: table top + 5 mm
    workspace_max: Tuple[float, float, float] = (0.70, 0.60, 1.60)
    min_arm_separation_m: float = 0.12          # between the two TCPs
    cmd_timeout_s: float = 0.30
    state_timeout_s: float = 0.20


class SafetyFilter:
    def __init__(self, cfg: Optional[SafetyConfig] = None):
        self.cfg = cfg or SafetyConfig()
        self.latched: Optional[str] = None
        self.last_cmd_t: Optional[float] = None
        self.events: List[Dict[str, Any]] = []

    def estop(self, reason: str = "operator e-stop"):
        self.latched = reason

    def reset(self, operator_ack: bool):
        if not operator_ack:
            raise PermissionError("reset needs an explicit operator acknowledgement")
        self.latched = None

    def _ev(self, now, kind, arm=None, **kw):
        e = {"t": now, "kind": kind, "arm": arm, **kw}; self.events.append(e); return e

    def filter(self, cmd: Optional[Dict[str, Dict[str, Any]]], state: Dict[str, Dict[str, Any]], now: float) -> Tuple[Dict[str, Dict[str, Any]], str, List[Dict[str, Any]]]:
        """cmd: arm -> {q (7 rad), gripper (0..1)} or None (no new command this tick).
        state: arm -> {q, gripper, t (measurement time), tcp_world (3,) or None, error_code}.
        Returns (command to send, status, events). On HOLD/STOP the command is the measured state (hold still)."""
        c = self.cfg; evs = []
        hold_cmd = {a: {"q": np.asarray(s["q"], float), "gripper": float(s["gripper"])} for a, s in state.items()}
        for a, s in state.items():
            if s.get("error_code"):
                self.latched = self.latched or f"robot error {s['error_code']} on {a}"
            if now - float(s["t"]) > c.state_timeout_s:
                self.latched = self.latched or f"stale state on {a} ({now - float(s['t']):.2f} s)"
            tcp = s.get("tcp_world")
            if tcp is not None and (np.any(np.asarray(tcp) < c.workspace_min) or np.any(np.asarray(tcp) > c.workspace_max)):
                self.latched = self.latched or f"{a} TCP outside workspace at {np.round(tcp, 3).tolist()}"
        tcps = [np.asarray(s["tcp_world"]) for s in state.values() if s.get("tcp_world") is not None]
        if len(tcps) == 2 and np.linalg.norm(tcps[0] - tcps[1]) < c.min_arm_separation_m:
            self.latched = self.latched or f"arms closer than {c.min_arm_separation_m} m"
        if self.latched:
            evs.append(self._ev(now, "stop", reason=self.latched))
            return hold_cmd, STOP, evs
        if cmd:
            self.last_cmd_t = now
        if self.last_cmd_t is None or now - self.last_cmd_t > c.cmd_timeout_s or not cmd:
            if self.last_cmd_t is not None and now - self.last_cmd_t > c.cmd_timeout_s:
                evs.append(self._ev(now, "hold", reason="command watchdog"))
            return hold_cmd, HOLD, evs
        out = {}
        lo, hi = c.limits_rad[:, 0] + c.margin_rad, c.limits_rad[:, 1] - c.margin_rad
        for a, s in state.items():
            q_now = np.asarray(s["q"], float)
            if a not in cmd:
                out[a] = hold_cmd[a]; continue
            q_t = np.asarray(cmd[a]["q"], float)
            if not np.all(np.isfinite(q_t)) or q_t.shape != (7,):
                self.latched = f"invalid command for {a}"; evs.append(self._ev(now, "stop", a, reason=self.latched))
                return hold_cmd, STOP, evs
            q_c = np.clip(q_t, lo, hi)
            if not np.allclose(q_c, q_t):
                evs.append(self._ev(now, "clip_limits", a, joints=np.where(~np.isclose(q_c, q_t))[0].tolist()))
            dq = q_c - q_now; m = np.max(np.abs(dq))
            if m > c.max_joint_step_rad:
                q_c = q_now + dq * (c.max_joint_step_rad / m)
                evs.append(self._ev(now, "clip_step", a, requested_rad=float(m)))
            g_t = float(np.clip(cmd[a].get("gripper", s["gripper"]), 0.0, 1.0))
            g_c = float(np.clip(g_t, s["gripper"] - c.max_gripper_step, s["gripper"] + c.max_gripper_step))
            out[a] = {"q": q_c, "gripper": g_c}
        return out, OK, evs
