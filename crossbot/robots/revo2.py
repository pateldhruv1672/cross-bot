"""BrainCo Revo2 hand interface for the Unitree G1 (sim + real).

Six actuated DoF per hand, in the order of BrainCo's SDK (`bc_stark_sdk` FingerId 1..6: Thumb, ThumbAux, Index,
Middle, Ring, Pinky) so a 6-vector means the same thing in simulation and on the hardware:

    0 thumb_flex  -> {side}_thumb_proximal_joint     (distal follows x1,     URDF mimic)
    1 thumb_rot   -> {side}_thumb_metacarpal_joint   (thumb rotation / abduction)
    2 index       -> {side}_index_proximal_joint     (distal follows x1.155, URDF mimic)
    3 middle      -> {side}_middle_proximal_joint    (distal x1.155)
    4 ring        -> {side}_ring_proximal_joint      (distal x1.155)
    5 pinky       -> {side}_pinky_proximal_joint     (distal x1.155)

Commands are normalized 0 (open, URDF lower limit) .. 1 (closed, URDF upper limit). Limits and mimic ratios are read
from the G1 URDF (`crossbot.robots.g1.model`). The SDK's unified position range is 0..1000 (0 open, 1000 closed).
The linear map 0..1 <-> 0..1000 <-> URDF range is an assumption until checked against a real hand (see docs/ROBOT_G1.md).
"""
from __future__ import annotations

import asyncio
import threading
from typing import Optional

import numpy as np

from .g1.model import G1Model, default_model

DOF = ("thumb_flex", "thumb_rot", "index", "middle", "ring", "pinky")
_LEADER = {"thumb_flex": "thumb_proximal", "thumb_rot": "thumb_metacarpal", "index": "index_proximal",
           "middle": "middle_proximal", "ring": "ring_proximal", "pinky": "pinky_proximal"}
SDK_MAX = 1000
SIDES = ("left", "right")


class Revo2Hand:
    """Mapping between normalized 6-DoF commands and the URDF joints of one Revo2 hand (incl. mimic distals)."""

    def __init__(self, side: str, model: Optional[G1Model] = None):
        if side not in SIDES:
            raise ValueError(side)
        self.side, self.model = side, model or default_model()
        self.actuated = [f"{side}_{_LEADER[d]}_joint" for d in DOF]
        J = self.model.joints
        self.lo = np.array([J[n].lower for n in self.actuated])
        self.hi = np.array([J[n].upper for n in self.actuated])
        # mimic followers: (follower, leader, multiplier, offset, follower lower, follower upper)
        self.mimics = [(j.name, j.mimic[0], j.mimic[1], j.mimic[2], j.lower, j.upper) for j in J.values()
                       if j.mimic is not None and j.mimic[0] in self.actuated]
        self.joint_names = self.actuated + [m[0] for m in self.mimics]

    def to_joint_targets(self, cmd) -> dict:
        """Normalized 6-vector -> joint targets for actuated and mimic joints (radians)."""
        c = np.clip(np.asarray(cmd, float).reshape(6), 0.0, 1.0)
        q = self.lo + c * (self.hi - self.lo)
        out = dict(zip(self.actuated, q.tolist()))
        for f, lead, mult, off, flo, fhi in self.mimics:
            out[f] = float(np.clip(mult * out[lead] + off, flo, fhi))
        return out

    def from_joint_positions(self, q: dict) -> np.ndarray:
        """Joint positions (only the 6 actuated joints are read) -> normalized 6-vector."""
        v = np.array([q[n] for n in self.actuated], float)
        return np.clip((v - self.lo) / (self.hi - self.lo), 0.0, 1.0)

    @staticmethod
    def to_sdk_positions(cmd) -> list:
        """Normalized 6-vector -> SDK unified positions (ints 0..1000, same finger order)."""
        return [int(round(float(x) * SDK_MAX)) for x in np.clip(np.asarray(cmd, float).reshape(6), 0.0, 1.0)]

    @staticmethod
    def from_sdk_positions(pos) -> np.ndarray:
        return np.clip(np.asarray(list(pos), float).reshape(6) / SDK_MAX, 0.0, 1.0)


GRASPS = {"open": [0.0] * 6, "fist": [1.0, 0.5, 1.0, 1.0, 1.0, 1.0], "pinch": [0.6, 0.8, 0.7, 0.0, 0.0, 0.0],
          "power": [0.7, 0.9, 0.9, 0.9, 0.9, 0.9], "point": [0.8, 0.5, 0.0, 1.0, 1.0, 1.0]}


class Revo2SimBackend:
    """Both hands in a simulator: keeps the commanded 6-vectors and produces joint targets for every hand joint
    (mimic distals included, so it also works where the physics engine ignores URDF mimic tags, e.g. PhysX with the
    Newton mimic schema in the converted USD)."""

    def __init__(self, model: Optional[G1Model] = None):
        self.hands = {s: Revo2Hand(s, model) for s in SIDES}
        self.cmd = {s: np.zeros(6) for s in SIDES}

    def command(self, side: str, cmd) -> None:
        self.cmd[side] = np.clip(np.asarray(GRASPS[cmd] if isinstance(cmd, str) else cmd, float).reshape(6), 0, 1)

    def joint_targets(self) -> dict:
        out = {}
        for s in SIDES:
            out.update(self.hands[s].to_joint_targets(self.cmd[s]))
        return out

    def read(self, joint_positions: dict) -> dict:
        return {s: self.hands[s].from_joint_positions(joint_positions) for s in SIDES}


class Revo2RealBackend:
    """One real Revo2 over RS-485 Modbus through BrainCo's official Python SDK `bc-stark-sdk` (>=2.0.9,<3,
    `from bc_stark_sdk import main_mod`). Calls used, checked against bc-stark-sdk 2.0.9 and the examples in
    github.com/BrainCoTech/brainco-hand-sdk (python/revo2): `await modbus_open(port, Baudrate)`,
    `await ctx.get_device_info(slave_id)`, `await ctx.set_finger_positions(slave_id, [6 x 0..1000])`,
    `await ctx.set_finger_positions_and_durations(slave_id, positions, durations_ms)`,
    `await ctx.get_motor_status(slave_id)` (-> .positions 0..1000), `modbus_close(ctx)`.
    Not yet run against a physical hand. Defaults follow BrainCo's dual-hand example (left 0x7e, right 0x7f, 460800)."""

    DEFAULT_SLAVE = {"left": 0x7E, "right": 0x7F}

    def __init__(self, side: str, port: str, baud: str = "Baud460800", slave_id: Optional[int] = None):
        from bc_stark_sdk import main_mod as libstark     # hardware-only dependency: pip install "bc-stark-sdk>=2.0.9,<3"
        self.lib, self.side, self.port = libstark, side, port
        self.baud = getattr(libstark.Baudrate, baud)
        self.slave = self.DEFAULT_SLAVE[side] if slave_id is None else slave_id
        self.hand = Revo2Hand(side)
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self.ctx = None
        self.info = None

    def _run(self, coro, timeout=2.0):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    @staticmethod
    async def _maybe(x):
        return await x if asyncio.iscoroutine(x) or isinstance(x, asyncio.Future) else x

    def connect(self) -> str:
        async def go():
            ctx = await self._maybe(self.lib.modbus_open(self.port, self.baud))
            info = await self._maybe(ctx.get_device_info(self.slave))
            return ctx, info
        self.ctx, self.info = self._run(go(), timeout=10.0)
        return getattr(self.info, "description", str(self.info))

    def command(self, cmd, duration_ms: Optional[int] = None) -> None:
        pos = Revo2Hand.to_sdk_positions(GRASPS[cmd] if isinstance(cmd, str) else cmd)
        if duration_ms is None:
            self._run(self._maybe(self.ctx.set_finger_positions(self.slave, pos)))
        else:
            self._run(self._maybe(self.ctx.set_finger_positions_and_durations(self.slave, pos, [int(duration_ms)] * 6)))

    def read(self) -> np.ndarray:
        st = self._run(self._maybe(self.ctx.get_motor_status(self.slave)))
        return Revo2Hand.from_sdk_positions(st.positions)

    def close(self) -> None:
        if self.ctx is not None:
            self._run(self._maybe(self.lib.modbus_close(self.ctx)))
            self.ctx = None
        self._loop.call_soon_threadsafe(self._loop.stop)
