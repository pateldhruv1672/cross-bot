"""Go2-local exploration executor: the robot's own loop that turns scheduler decisions into Nav2 goals.

Owned by the Go2 agent (user 2026-11-12 02:00: each robot has its own agentic system; no fleet planner). Pure logic, no
ROS: the ROS node (tools/pilot/go2_explore_node.py) feeds it pose / map / perception health / frontier scores / Nav2
results and executes the returned actions. Same code for simulation and hardware; only the adapters differ.

Phases
  SWEEP   in-place RIGHT rotation (no forward velocity) so SLAM sees all around before the first goal. Allowed only when
          the robot's own footprint ring is free of occupied cells in the current map (collision gate); it ends after a
          full turn once the heading points at the most open direction (longest free ray), or after max_sweep_rad.
  RUN     scheduler.decide() -> send one Nav2 goal at a time; on result feed scheduler.result(); a goal that runs longer
          than goal_timeout_s is cancelled and counted as a failure (bounded retries / backoff live in the scheduler).
  PAUSE   control pause, localization lost, Go2 perception unhealthy/lagging (robots.go2 in /perception/status):
          active goal cancelled, zero velocity, nothing marked seen.
  STOP    control stop: cancel, zero velocity, terminal.
All times are the ROS / sim clock (seconds).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from crossbot.pilot.exploration import ExplorationScheduler, Grid, perception_for


@dataclass
class ExecutorConfig:
    sweep_wz: float = -0.5                 # rad/s, negative = right turn
    sweep_min_rad: float = 2 * math.pi
    sweep_max_rad: float = 3 * math.pi
    sweep_heading_tol_rad: float = 0.35
    footprint_check_m: float = 0.45        # occupied cells within this radius block the sweep
    goal_timeout_s: float = 120.0
    localization_max_age_s: float = 1.0
    open_ray_max_m: float = 6.0


@dataclass
class Actions:
    cmd_vel: Optional[Tuple[float, float, float]] = None     # SWEEP velocity intent / zero on pause (legacy; see spin_rad)
    spin_rad: Optional[float] = None                          # SWEEP as a Go2 'survey' skill: next in-place turn [rad], < 0 = right
    stop: bool = False                                        # stop whatever motion command is in flight (pause / stop)
    send_goal: Optional[Tuple[float, float, float]] = None   # world x, y, yaw
    goal_key: Optional[str] = None
    cancel_goal: bool = False
    frontiers: Optional[List[dict]] = None                    # to publish on /go2/explore/frontiers
    status: Dict = field(default_factory=dict)


def open_heading(grid: Grid, xy, max_m: float = 6.0, n: int = 36) -> Optional[float]:
    """Heading of the longest free ray from xy in the current map (unknown counts as free-to-explore, occupied stops)."""
    best = None
    for k in range(n):
        a = 2 * math.pi * k / n - math.pi
        d = 0.0
        step = grid.resolution
        while d < max_m:
            d += step
            r, c = grid.world_to_cell(xy[0] + d * math.cos(a), xy[1] + d * math.sin(a))
            if r < 0 or c < 0 or r >= grid.data.shape[0] or c >= grid.data.shape[1]:
                break
            if grid.data[r, c] >= 50:
                break
        if best is None or d > best[0]:
            best = (d, a)
    return None if best is None else best[1]


def footprint_clear(grid: Optional[Grid], xy, radius: float) -> bool:
    if grid is None:
        return False
    r0, c0 = grid.world_to_cell(*xy)
    k = int(math.ceil(radius / grid.resolution))
    h, w = grid.data.shape
    for dr in range(-k, k + 1):
        for dc in range(-k, k + 1):
            if (dr * dr + dc * dc) * grid.resolution ** 2 > radius ** 2:
                continue
            r, c = r0 + dr, c0 + dc
            if 0 <= r < h and 0 <= c < w and grid.data[r, c] >= 50:
                return False
    return True


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class ExploreExecutor:
    def __init__(self, scheduler: ExplorationScheduler, cfg: ExecutorConfig = ExecutorConfig(), sweep: bool = True):
        self.s, self.cfg = scheduler, cfg
        self.phase = "SWEEP" if sweep else "RUN"
        self.sweep_acc = 0.0
        self.sweep_last_yaw: Optional[float] = None
        self.sweep_target: Optional[float] = None
        self.goal: Optional[dict] = None
        self.events: List[dict] = []

    def _log(self, t, **kw):
        self.events.append(dict(t=round(t, 3), **kw))

    def sweep_chunk(self, yaw: float, chunk: float = math.pi / 2) -> float:
        """Magnitude of the next right turn (survey skill): until sweep_min, then to the open heading, never past sweep_max."""
        left_max = max(0.0, self.cfg.sweep_max_rad - self.sweep_acc)
        if self.sweep_acc < self.cfg.sweep_min_rad or self.sweep_target is None:
            rem = max(self.cfg.sweep_min_rad - self.sweep_acc, 0.0) or left_max
        else:
            rem = (yaw - self.sweep_target) % (2 * math.pi)          # clockwise angle to the open heading
        return max(0.05, min(chunk, rem, left_max if left_max > 0 else chunk))

    def on_nav_result(self, t: float, ok: bool, perception_ok: bool, reason: str = ""):
        if not self.goal:
            return
        g = self.goal
        self.s.result(g["key"], ok, t, g["pose"][:2])
        if ok and g["key"].startswith("region:"):
            self.s.mark_viewed(g["key"].split(":", 1)[1], t, perception_ok)
        self._log(t, ev="goal_done", key=g["key"], ok=ok, reason=reason)
        self.goal = None

    def tick(self, t: float, pose: Optional[Tuple[float, float, float]], pose_age_s: float, grid: Optional[Grid],
             perception: Optional[dict], frontiers: Optional[Sequence[dict]] = None,
             frontier_scores: Optional[Dict[str, dict]] = None, memory_fresh: Optional[Dict[str, float]] = None) -> Actions:
        a = Actions()
        localized = pose is not None and pose_age_s <= self.cfg.localization_max_age_s
        p = perception_for(perception, self.s.cfg.robot)
        perc_ok = bool(p.get("healthy")) and float(p.get("lag_s", math.inf)) <= self.s.cfg.perception_max_lag_s
        a.status = {"phase": self.phase, "t": round(t, 3), "localized": localized, "perception_ok": perc_ok,
                    "goal": self.goal and {"key": self.goal["key"], "pose": self.goal["pose"], "since": self.goal["t"]}}
        if self.s.stopped or self.s.paused or not localized:
            why = "stop" if self.s.stopped else ("paused" if self.s.paused else "localization lost")
            if self.goal:
                a.cancel_goal = True; self._log(t, ev="cancel", key=self.goal["key"], why=why); self.goal = None
            a.cmd_vel = (0.0, 0.0, 0.0); a.stop = True
            a.status.update(phase="STOP" if self.s.stopped else "PAUSE", why=why)
            return a
        x, y, yaw = pose
        if self.phase == "SWEEP":
            if not footprint_clear(grid, (x, y), self.cfg.footprint_check_m):
                self.phase = "RUN"; self._log(t, ev="sweep_skipped", why="occupied cells inside footprint ring or no map")
            else:
                if self.sweep_last_yaw is not None:
                    self.sweep_acc += abs(_wrap(yaw - self.sweep_last_yaw))
                self.sweep_last_yaw = yaw
                if self.sweep_target is None and self.sweep_acc >= self.cfg.sweep_min_rad * 0.75:
                    self.sweep_target = open_heading(grid, (x, y), self.cfg.open_ray_max_m)
                done = self.sweep_acc >= self.cfg.sweep_max_rad or (
                    self.sweep_acc >= self.cfg.sweep_min_rad and (self.sweep_target is None or abs(_wrap(yaw - self.sweep_target)) <= self.cfg.sweep_heading_tol_rad))
                if done:
                    self.phase = "RUN"; a.cmd_vel = (0.0, 0.0, 0.0)
                    self._log(t, ev="sweep_done", turned_rad=round(self.sweep_acc, 3), heading=round(yaw, 3), target=self.sweep_target)
                else:
                    a.cmd_vel = (0.0, 0.0, self.cfg.sweep_wz)
                    a.spin_rad = -self.sweep_chunk(yaw)
                    a.status.update(phase="SWEEP", turned_rad=round(self.sweep_acc, 3))
                    return a
        # RUN
        if grid is not None:
            cands = self.s.frontier_candidates(grid, (x, y), t, frontiers)
            a.frontiers = [{"key": c["key"], "x": c["centroid"][0], "y": c["centroid"][1], "cells": c["cells"],
                            "goal": list(c["goal"]), "dist": round(c["dist"], 3), "origin": c["origin"]} for c in cands]
        if self.goal:
            if t - self.goal["t"] > self.cfg.goal_timeout_s:
                a.cancel_goal = True
                self.on_nav_result(t, False, perc_ok, "timeout")
            return a
        if not perc_ok:
            a.status.update(phase="PAUSE", why="Go2 perception unavailable")
            return a
        d = self.s.decide(t, grid, (x, y), localized=True, perception=perception, memory_fresh=memory_fresh,
                          frontiers=frontiers, frontier_scores=frontier_scores)
        a.status["decision"] = {"action": d.action, "reason": d.reason, "target": d.target, "mode": d.mode, "score": d.score}
        if d.action == "goto":
            self.goal = {"key": d.target, "pose": d.goal, "t": t}
            a.send_goal, a.goal_key = d.goal, d.target
            self._log(t, ev="goal", key=d.target, pose=[round(v, 3) for v in d.goal], reason=d.reason)
        return a
