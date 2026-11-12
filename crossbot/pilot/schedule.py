"""Phase schedules for the pilot.

G1: ``"stand:4,reach:6,hands:4,stand:3"``; phases ``stand`` (zero velocity, hold arms), ``walk:<s>:<vx>[:<vy>:<wz>]``,
``reach`` (both wrists to the IK targets), ``hands`` (Revo2 grasp cycle), ``home`` (wrists back to the start pose).
Go2: ``"stand:3,walk:4:0.3,stand:1,turn:3:0:0:-0.5"``; every phase is ``name:seconds[:vx:vy:wz]`` with velocities in
the base yaw frame (the sport-mode Move / cmd_vel convention).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class Phase:
    name: str
    start: float
    end: float
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0

    @property
    def duration(self) -> float:
        return self.end - self.start


def parse(spec: str) -> List[Phase]:
    phases, t = [], 0.0
    for item in [s.strip() for s in spec.split(",") if s.strip()]:
        parts = item.split(":")
        if len(parts) < 2:
            raise ValueError(f"phase {item!r} needs name:seconds")
        name, dur = parts[0], float(parts[1])
        if dur <= 0:
            raise ValueError(f"phase {item!r} has non-positive duration")
        v = [float(x) for x in parts[2:5]] + [0.0] * (3 - len(parts[2:5]))
        phases.append(Phase(name, t, t + dur, *v))
        t += dur
    if not phases:
        raise ValueError("empty schedule")
    return phases


class Schedule:
    def __init__(self, spec: str):
        self.spec = spec
        self.phases = parse(spec)

    @property
    def total(self) -> float:
        return self.phases[-1].end

    def at(self, t: float) -> Tuple[Optional[Phase], float]:
        """Phase active at schedule time ``t`` (None after the end) and the time spent in it."""
        for p in self.phases:
            if p.start <= t < p.end:
                return p, t - p.start
        return None, 0.0


DEFAULT_G1 = "stand:4,reach:6,hands:5,home:3,stand:2"
DEFAULT_GO2 = "stand:3,walk:4:0.3,stand:1.5,turn_right:3:0:0:-0.5,stand:1,turn_left:3:0:0:0.5,stand:2"

# Revo2 grasp cycle during a "hands" phase (normalized grasp names from crossbot.robots.revo2.GRASPS)
HAND_CYCLE = (("pinch", 0.0), ("open", 1.25), ("power", 2.5), ("open", 3.75))


def hand_grasp(t_in_phase: float) -> str:
    g = HAND_CYCLE[0][0]
    for name, t0 in HAND_CYCLE:
        if t_in_phase >= t0:
            g = name
    return g
