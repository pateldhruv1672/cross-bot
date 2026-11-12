"""One control loop for the twin and the real bench.

modes:
  shadow  - the policy runs on live observations and its actions are safety-filtered and RECORDED, but the robot
            holds still (or is driven by teleop). First step on hardware: compares what the policy would do with
            what is safe, with zero risk.
  execute - safety-filtered actions are sent. On hardware only with the motion gate open (see xarm_real.py).
Every step is written in the shared episode format, including proposed vs sent action and safety events, so sim
and real rollouts are directly comparable.
"""
from __future__ import annotations
import time
from typing import Any, Callable, Dict, Optional
import numpy as np
from ..hal.safety import SafetyFilter, OK


class BenchRunner:
    def __init__(self, bench, policy: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]], safety: Optional[SafetyFilter] = None,
                 writer=None, mode: str = "shadow", control_hz: float = 15.0, clock=time.time, sleep=time.sleep):
        if mode not in ("shadow", "execute"):
            raise ValueError(mode)
        self.bench, self.policy, self.safety, self.writer = bench, policy, safety or SafetyFilter(), writer
        self.mode, self.dt, self.clock, self.sleep = mode, 1.0 / control_hz, clock, sleep
        self.stats = {"steps": 0, "sent": 0, "held": 0, "stopped": 0, "clipped": 0}

    def step(self) -> str:
        t0 = self.clock()
        frames, Tw, ts = self.bench.read_frames()
        state = self.bench.read_state()
        obs = {"frames": frames, "T_world_cam": Tw, "state": state, "t": t0}
        proposed = self.policy(obs)
        now = self.clock()
        safe, status, events = self.safety.filter(proposed, state, now)
        sent = None
        if self.mode == "execute" and status == OK:
            self.bench.send(safe); sent = safe; self.stats["sent"] += 1
        else:
            self.bench.hold(); self.stats["held" if status != "stop" else "stopped"] += 1
        self.stats["clipped"] += sum(1 for e in events if e["kind"].startswith("clip"))
        if self.writer is not None:
            arms = {a: {"q": np.asarray(s["q"]).tolist(), "gripper": float(s["gripper"]), "gripper_raw": s.get("gripper_raw"),
                        "tcp_T_base": np.asarray(s["tcp_T_base"]).tolist(), "t_state": s["t"], "error_code": s.get("error_code", 0)} for a, s in state.items()}
            enc = lambda c: None if c is None else {a: {"q": np.asarray(v["q"]).tolist(), "gripper": float(v["gripper"])} for a, v in c.items()}
            self.writer.write_step(t_wall=t0, arms=arms, frames=frames, T_world_cam=Tw, t_sensor=ts,
                                   action={"type": "joint_position", "mode": self.mode, "status": status, "proposed": enc(proposed), "sent": enc(sent)},
                                   safety_events=events, policy_latency_s=now - t0)
        self.stats["steps"] += 1
        self.sleep(max(0.0, self.dt - (self.clock() - t0)))
        return status

    def run(self, steps: int) -> Dict[str, int]:
        for _ in range(steps):
            if self.step() == "stop":
                break
        return self.stats
