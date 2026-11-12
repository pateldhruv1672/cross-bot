"""Continuous exploration scheduler for a mobile robot (Go2 in the coffee lab; any robot/env via the env pack).

Policy (environment-agnostic; parameters from the env pack's optional ``exploration:`` block):
  1. EXPLORE: while frontier clusters (free cells next to unknown, >= min_frontier_cells) remain, go to the best
     frontier (size / (1 + travel distance)), skipping blacklisted ones.
  2. REVISIT: afterwards, revisit regions by staleness: (now - last_observed) / revisit_period * weight, boosted by
     task requests (e.g. the G1 asks for a fresh customer location -> ``request_resurvey('seating_area')``). Never a
     blind fixed loop: a region seen recently is not revisited.
  3. Freshness evidence for a region = latest of (a) this robot reaching a viewpoint of it while perception was healthy,
     (b) the newest measured memory observation inside it (provided by the caller from shared memory). Authored
     layout is never freshness evidence.
  4. Safety: STOP (control) > PAUSE (control, localization lost, perception unhealthy/lagging) > goals. While paused or
     unhealthy nothing is marked seen. Goal failures: bounded retries, then the target is blacklisted with exponential
     backoff. Goals are refused if not free for the robot radius on the current map.
The scheduler only decides; execution (Nav2 NavigateToPose), perception and memory are separate processes.
Frames: grids come in the SLAM ``map`` frame with a ``world <- map`` transform; all decisions are in ``world``
(coffee-lab frame = shared memory 'map').
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ExplorationConfig:
    robot: str = "go2"
    robot_radius_m: float = 0.40
    min_frontier_cells: int = 8
    frontier_blacklist_radius_m: float = 0.6
    view_distance_m: float = 1.5
    default_revisit_period_s: float = 120.0
    region_weights: Dict[str, float] = field(default_factory=dict)
    region_periods_s: Dict[str, float] = field(default_factory=dict)
    request_boost: float = 5.0
    max_retries: int = 2
    backoff_s: float = 30.0
    backoff_max_s: float = 300.0
    perception_max_lag_s: float = 3.0
    min_revisit_score: float = 1.0
    vlm_ttl_s: float = 10.0
    vlm_block_conf: float = 0.8

    @classmethod
    def from_pack(cls, pack: dict, robot: str) -> "ExplorationConfig":
        ex = dict((pack or {}).get("exploration") or {})
        ex.update((ex.pop("robots", {}) or {}).get(robot, {}))
        known = {k: v for k, v in ex.items() if k in cls.__dataclass_fields__}
        return cls(robot=robot, **known)


@dataclass
class Region:
    id: str
    polygon: List[Tuple[float, float]]
    weight: float = 1.0

    @property
    def centroid(self) -> Tuple[float, float]:
        p = np.asarray(self.polygon, float)
        return float(p[:, 0].mean()), float(p[:, 1].mean())


@dataclass
class Grid:
    """Occupancy grid in its own frame (nav_msgs convention: -1 unknown, 0..100 occupancy, row = y)."""
    data: np.ndarray
    resolution: float
    origin_xy: Tuple[float, float]
    T_world_grid: np.ndarray = field(default_factory=lambda: np.eye(3))   # 2D homogeneous world <- grid frame

    def free(self) -> np.ndarray:
        return (self.data >= 0) & (self.data < 50)

    def unknown(self) -> np.ndarray:
        return self.data < 0

    def cell_to_world(self, r, c):
        g = np.array([self.origin_xy[0] + (c + 0.5) * self.resolution, self.origin_xy[1] + (r + 0.5) * self.resolution, 1.0])
        w = self.T_world_grid @ g
        return float(w[0]), float(w[1])

    def world_to_cell(self, x, y):
        g = np.linalg.solve(self.T_world_grid, np.array([x, y, 1.0]))
        return int(math.floor((g[1] - self.origin_xy[1]) / self.resolution)), int(math.floor((g[0] - self.origin_xy[0]) / self.resolution))

    def disc_free(self, x, y, radius) -> bool:
        r0, c0 = self.world_to_cell(x, y)
        k = int(math.ceil(radius / self.resolution))
        h, w = self.data.shape
        fr = self.free()
        for dr in range(-k, k + 1):
            for dc in range(-k, k + 1):
                if (dr * dr + dc * dc) * self.resolution ** 2 > radius ** 2:
                    continue
                r, c = r0 + dr, c0 + dc
                if r < 0 or c < 0 or r >= h or c >= w or not fr[r, c]:
                    return False
        return True


def frontier_clusters(grid: Grid, min_cells: int) -> List[List[Tuple[int, int]]]:
    free, unk = grid.free(), grid.unknown()
    h, w = free.shape
    nb = np.zeros_like(free)
    nb[1:, :] |= unk[:-1, :]; nb[:-1, :] |= unk[1:, :]; nb[:, 1:] |= unk[:, :-1]; nb[:, :-1] |= unk[:, 1:]
    front = free & nb
    seen = np.zeros_like(front)
    out = []
    for r, c in zip(*np.nonzero(front)):
        if seen[r, c]:
            continue
        q, cl = deque([(r, c)]), []
        seen[r, c] = True
        while q:
            a, b = q.popleft(); cl.append((a, b))
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    x, y = a + da, b + db
                    if 0 <= x < h and 0 <= y < w and front[x, y] and not seen[x, y]:
                        seen[x, y] = True; q.append((x, y))
        if len(cl) >= min_cells:
            out.append(cl)
    return out


def frontier_key(x: float, y: float, q: float = 0.25) -> str:
    """Stable id for a frontier centroid (quantised), shared with the perception scorer."""
    return f"f@{round(x / q) * q:.2f},{round(y / q) * q:.2f}"


def perception_for(status: Optional[dict], robot: str) -> dict:
    """Per-robot health from /perception/status (PR #48: robots.<id>); falls back to the global fields. A global
    stop/pause still applies to every robot."""
    s = status or {}
    r = (s.get("robots") or {}).get(robot)
    if r is None:
        return s
    out = dict(r)
    if s.get("state") in ("paused", "stopped"):
        out["healthy"] = False
    return out


def combine_score(c: dict, scores: Optional[Dict[str, dict]], t: float, cfg) -> Optional[float]:
    """size / (1 + d), times (0.5 + vlm) when a fresh VLM score exists (sim clock, TTL cfg.vlm_ttl_s). A frontier is
    dropped only when the VLM says blocked with blocked_confidence >= cfg.vlm_block_conf; no_view, timeout, error or
    stale scores keep the geometric score. Returns None for a dropped frontier."""
    base = c["cells"] / (1.0 + c["dist"])
    s = (scores or {}).get(c["key"])
    if not s:
        return base
    age = s.get("age_s")
    ks = s.get("keyframe_stamp")
    if age is None and ks is not None:
        age = t - float(ks)
    fresh = age is not None and float(age) <= cfg.vlm_ttl_s
    if not fresh:
        return base
    if s.get("blocked") and float(s.get("blocked_confidence") or 0.0) >= cfg.vlm_block_conf:
        return None
    v = s.get("vlm")
    if v is None or s.get("source") != "vlm":
        return base
    return base * (0.5 + float(v))


@dataclass
class Decision:
    action: str                      # goto | pause | stop | idle
    reason: str
    goal: Optional[Tuple[float, float, float]] = None     # world x, y, yaw
    target: Optional[str] = None     # frontier:<i> | region:<id>
    mode: Optional[str] = None       # explore | revisit
    score: Optional[float] = None


class ExplorationScheduler:
    def __init__(self, cfg: ExplorationConfig, regions: Sequence[Region] = ()):
        self.cfg = cfg
        self.regions = {r.id: r for r in regions}
        self.visited: Dict[str, float] = {}           # region id -> time this robot viewed it with healthy perception
        self.requests: Dict[str, float] = {}          # region id -> request time (task-driven resurvey)
        self.fail: Dict[str, int] = {}
        self.blacklist: Dict[str, Tuple[float, Tuple[float, float]]] = {}   # target -> (until, xy)
        self.backoff: Dict[str, float] = {}
        self.paused = False
        self.stopped = False
        self.log: List[dict] = []

    # ---------------- control ----------------
    def control(self, cmd: str, t: float):
        cmd = cmd.strip()
        if cmd == "pause":
            self.paused = True
        elif cmd == "resume":
            self.paused = False
        elif cmd == "stop":
            self.stopped = True
        elif cmd.startswith("resurvey:"):
            self.request_resurvey(cmd.split(":", 1)[1], t)
        else:
            raise ValueError(f"unknown control {cmd!r}")
        self.log.append({"t": t, "control": cmd})

    def request_resurvey(self, region_id: str, t: float):
        if region_id not in self.regions:
            raise KeyError(region_id)
        self.requests[region_id] = t

    # ---------------- evidence ----------------
    def mark_viewed(self, region_id: str, t: float, perception_healthy: bool):
        """Called by the executor when the robot reached a region viewpoint. Ignored unless perception was healthy."""
        if perception_healthy and region_id in self.regions:
            self.visited[region_id] = max(self.visited.get(region_id, -1e18), t)
            self.requests.pop(region_id, None)
            return True
        return False

    def result(self, target: str, ok: bool, t: float, xy: Optional[Tuple[float, float]] = None):
        if ok:
            self.fail.pop(target, None); self.backoff.pop(target, None)
            return
        n = self.fail.get(target, 0) + 1
        self.fail[target] = n
        if n > self.cfg.max_retries:
            b = min(self.cfg.backoff_max_s, self.backoff.get(target, self.cfg.backoff_s / 2) * 2)
            self.backoff[target] = b
            self.blacklist[target] = (t + b, tuple(xy) if xy is not None else (math.nan, math.nan))
            self.fail[target] = 0
        self.log.append({"t": t, "target": target, "failed": n})

    def _blacklisted(self, target: str, xy, t: float) -> bool:
        for k, (until, bxy) in list(self.blacklist.items()):
            if t >= until:
                del self.blacklist[k]; continue
            if k == target:
                return True
            if xy is not None and not math.isnan(bxy[0]) and math.hypot(xy[0] - bxy[0], xy[1] - bxy[1]) < self.cfg.frontier_blacklist_radius_m:
                return True
        return False

    # ---------------- decision ----------------
    def staleness(self, t: float, memory_fresh: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        out = {}
        for rid, reg in self.regions.items():
            last = max(self.visited.get(rid, -math.inf), (memory_fresh or {}).get(rid, -math.inf))
            period = self.cfg.region_periods_s.get(rid, self.cfg.default_revisit_period_s)
            w = self.cfg.region_weights.get(rid, reg.weight)
            s = (math.inf if not math.isfinite(last) else (t - last) / period) * w
            if rid in self.requests:
                s = (s if math.isfinite(s) else 1e6) + self.cfg.request_boost
            out[rid] = s
        return out

    def _standoff_goal(self, grid: Grid, m, search_m: float = 1.2):
        """Free cell (robot disc fully in known free space) closest to the frontier centroid ``m``."""
        r0, c0 = grid.world_to_cell(m[0], m[1])
        k = int(search_m / grid.resolution)
        fr = grid.free()
        h, w = fr.shape
        cand = []
        for r in range(max(0, r0 - k), min(h, r0 + k + 1)):
            for c in range(max(0, c0 - k), min(w, c0 + k + 1)):
                if fr[r, c]:
                    x, y = grid.cell_to_world(r, c)
                    cand.append((math.hypot(x - m[0], y - m[1]), x, y))
        for _, x, y in sorted(cand)[:4000]:
            if grid.disc_free(x, y, self.cfg.robot_radius_m):
                return (x, y)
        return None

    def viewpoint(self, grid: Grid, reg: Region, robot_xy) -> Optional[Tuple[float, float, float]]:
        cx, cy = reg.centroid
        best = None
        for d in (self.cfg.view_distance_m, self.cfg.view_distance_m * 1.4, self.cfg.view_distance_m * 0.7):
            for k in range(24):
                a = 2 * math.pi * k / 24
                x, y = cx + d * math.cos(a), cy + d * math.sin(a)
                if not grid.disc_free(x, y, self.cfg.robot_radius_m):
                    continue
                dist = math.hypot(x - robot_xy[0], y - robot_xy[1])
                if best is None or dist < best[0]:
                    best = (dist, (x, y, math.atan2(cy - y, cx - x)))
            if best:
                return best[1]
        return None

    def frontier_candidates(self, grid: Grid, robot_xy, t: float, frontiers: Optional[Sequence[dict]] = None) -> List[dict]:
        """Candidates {key, centroid, goal, cells, origin}. `frontiers` (world frame) come from an external library
        (explore_lite markers via frontier_adapter); without them the built-in extractor runs. Goals are pulled back
        into known free space by the robot radius; blacklisted and unreachable-looking candidates are dropped."""
        out = []
        if frontiers is None:
            src = []
            for cl in frontier_clusters(grid, self.cfg.min_frontier_cells):
                pts = np.array([grid.cell_to_world(r, c) for r, c in cl])
                src.append({"x": float(pts[:, 0].mean()), "y": float(pts[:, 1].mean()), "cells": len(cl), "origin": "builtin"})
        else:
            src = [dict(f, origin=f.get("origin", "external")) for f in frontiers if not f.get("blacklisted")]
        for f in src:
            if f["cells"] < self.cfg.min_frontier_cells:
                continue
            goal = self._standoff_goal(grid, (f["x"], f["y"]))
            if goal is None:
                continue
            key = frontier_key(f["x"], f["y"])
            if self._blacklisted(key, goal, t):
                continue
            d = math.hypot(goal[0] - robot_xy[0], goal[1] - robot_xy[1])
            out.append({"key": key, "centroid": (f["x"], f["y"]), "goal": goal, "cells": int(f["cells"]), "dist": d, "origin": f["origin"]})
        return out

    def decide(self, t: float, grid: Optional[Grid], robot_xy, *, localized: bool, perception: Optional[dict] = None,
               memory_fresh: Optional[Dict[str, float]] = None, frontiers: Optional[Sequence[dict]] = None,
               frontier_scores: Optional[Dict[str, dict]] = None) -> Decision:
        if self.stopped:
            return Decision("stop", "stop requested")
        if self.paused:
            return Decision("pause", "paused by control")
        if not localized:
            return Decision("pause", "localization lost: no map->base transform or covariance too large")
        p = perception_for(perception, self.cfg.robot)
        if not p.get("healthy", False) or float(p.get("lag_s", math.inf)) > self.cfg.perception_max_lag_s:
            return Decision("pause", f"perception unavailable (healthy={p.get('healthy')}, lag_s={p.get('lag_s')})")
        if grid is None:
            return Decision("pause", "no map yet")
        # 1) frontiers (own extractor, or an external library's frontiers such as explore_lite)
        best = None
        for c in self.frontier_candidates(grid, robot_xy, t, frontiers):
            sc = combine_score(c, frontier_scores, t, self.cfg)
            if sc is None:
                continue
            if best is None or sc > best.score:
                yaw = math.atan2(c["centroid"][1] - robot_xy[1], c["centroid"][0] - robot_xy[0])
                src = (frontier_scores or {}).get(c["key"], {}).get("source", "geometric") if frontier_scores else "geometric"
                best = Decision("goto", f"frontier of {c['cells']} cells ({c['origin']}, score {src})", (c["goal"][0], c["goal"][1], yaw),
                                c["key"], "explore", sc)
        if best is not None:
            return best
        # 2) revisit by staleness (task requests boosted)
        st = sorted(self.staleness(t, memory_fresh).items(), key=lambda kv: -kv[1])
        for rid, s in st:
            if s < self.cfg.min_revisit_score and rid not in self.requests:
                break
            vp = self.viewpoint(grid, self.regions[rid], robot_xy)
            key = f"region:{rid}"
            if vp is None or self._blacklisted(key, vp[:2], t):
                continue
            why = "requested resurvey" if rid in self.requests else ("never observed" if not math.isfinite(s) else f"stale x{s:.1f}")
            return Decision("goto", why, vp, key, "revisit", s)
        return Decision("idle", "no frontier and every region fresh")
