"""Integration hooks between the pilot simulation and the other workstreams.

* ``CommandInbox``: external body commands (an agent, teleop, or a Nav2 /cmd_vel bridge) appended as JSON lines to
  ``<run>/commands.jsonl``; they apply while a robot's schedule is in an ``external`` phase or after it ends with
  ``--external-after``. Velocities are clamped to the policies' trained ranges by the controllers themselves.
* ``LiveState``: ``<run>/live_state.json`` (atomic, ~2 Hz) with the robots' observed poses, phases and events, the
  read-only observation an agent (LangGraph / AgentCanvas body graph) may consume.
* ``workstream_status``: which sensor / Nav2 / agent integrations exist in this checkout. Nothing is wired to an API
  that has not been published by its owning workstream.
"""
from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Dict, Optional

ROBOTS = ("go2", "g1")


class CommandInbox:
    def __init__(self, path: str):
        self.path = path
        self.pos = 0
        self.active: Dict[str, dict] = {}
        self.rejected = []
        self.accepted = 0

    def poll(self, t: float):
        if not os.path.exists(self.path):
            return
        with open(self.path, "r", encoding="utf-8") as f:
            f.seek(self.pos)
            chunk = f.read()
            # only consume complete lines
            cut = chunk.rfind("\n")
            if cut < 0:
                return
            self.pos += len(chunk[:cut + 1].encode("utf-8"))
        for line in chunk[:cut + 1].splitlines():
            if not line.strip():
                continue
            try:
                c = json.loads(line)
                robot = c["robot"]
                if robot not in ROBOTS:
                    raise ValueError(f"unknown robot {robot!r}")
                vel = [float(c.get(k, 0.0)) for k in ("vx", "vy", "wz")]
                if not all(abs(v) < 10 for v in vel):
                    raise ValueError("velocity out of sane range")
                dur = float(c.get("duration_s", 1.0))
                if not 0 < dur <= 30:
                    raise ValueError("duration_s must be in (0, 30]")
                self.active[robot] = {"vx": vel[0], "vy": vel[1], "wz": vel[2], "until": t + dur, "source": str(c.get("source", "?"))[:64], "received": t}
                self.accepted += 1
            except Exception as e:
                self.rejected.append({"t": t, "line": line[:200], "error": str(e)[:200]})

    def command(self, robot: str, t: float) -> Optional[dict]:
        c = self.active.get(robot)
        if c is None or t >= c["until"]:
            return None
        return c


class LiveState:
    def __init__(self, path: str, period_s: float = 0.5):
        self.path, self.period, self.last = path, period_s, -1e9

    def maybe_write(self, wall: float, state: dict, force: bool = False):
        if not force and wall - self.last < self.period:
            return False
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, default=str)
        os.replace(tmp, self.path)
        self.last = wall
        return True


def workstream_status(repo: str) -> dict:
    """What exists in this checkout, by file presence only (no imports with side effects)."""
    r = Path(repo)
    def has(p):
        return (r / p).exists()
    def spec(mod):
        try:
            return importlib.util.find_spec(mod) is not None
        except Exception:
            return False
    st = {
        "sensors": {"docs": has("docs/SENSORS.md"), "package": has("crossbot/sensors/__init__.py"),
                    "isaac_rig": has("crossbot/sensors/isaac_rig.py"),
                    "wired_in_pilot": False,
                    "note": "pilot uses its own recording cameras until crossbot/sensors publishes an Isaac rig API (docs/SENSORS.md)"},
        "nav2": {"docs": has("docs/NAVIGATION.md"), "package": has("crossbot/nav_stack/__init__.py"),
                 "wired_in_pilot": False,
                 "note": "no /cmd_vel bridge into this launcher yet; commands.jsonl is the interim external-command path"},
        "agents": {"langgraph_graph": has("crossbot/agent/graph.py"), "agentcanvas_body": has("crossbot/bodies/agentcanvas_body.py"),
                   "langgraph_installed": spec("langgraph"), "agentcanvas_installed": spec("agentcanvas"),
                   "wired_in_pilot": False,
                   "note": "agents can read live_state.json and write commands.jsonl; no agent drives this pilot yet"},
    }
    return st
