"""Coffee-lab carry route: A* on the published occupancy map (envs/coffee_lab/maps/coffee_lab.pgm, 5 cm cells) from the
tray pickup pose to a delivery pose (envs/coffee_lab/layout.yaml), shortened by line of sight and followed by a
pure-pursuit controller that outputs (vx, wz) for the G1. Stand-in for the Nav2 planner/controller in physics runs
where the room geometry is not loaded; the path itself respects the room's obstacles (inflated by the robot radius)."""
from __future__ import annotations

import heapq
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
MAP_DIR = REPO / "envs" / "coffee_lab" / "maps"


def load_map(inflate_m: float = 0.35):
    import yaml
    meta = yaml.safe_load((MAP_DIR / "coffee_lab.yaml").read_text())
    raw = (MAP_DIR / meta["image"]).read_bytes()
    # binary PGM (P5)
    parts, i = [], 0
    while len(parts) < 4:
        while raw[i:i + 1].isspace():
            i += 1
        if raw[i:i + 1] == b"#":
            while raw[i:i + 1] != b"\n":
                i += 1
            continue
        j = i
        while not raw[j:j + 1].isspace():
            j += 1
        parts.append(raw[i:j]); i = j
    w, h, maxv = int(parts[1]), int(parts[2]), int(parts[3])
    img = np.frombuffer(raw[i + 1:i + 1 + w * h], np.uint8).reshape(h, w).astype(float) / maxv
    occ = (1.0 - img) > meta["occupied_thresh"]
    unknown = ((1.0 - img) > meta["free_thresh"]) & ~occ
    blocked = occ | unknown
    r = int(math.ceil(inflate_m / meta["resolution"]))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (xx ** 2 + yy ** 2) <= r * r
    infl = np.zeros_like(blocked)
    for dy, dx in zip(*np.nonzero(disk)):
        dy -= r; dx -= r
        infl |= np.roll(np.roll(blocked, dy, 0), dx, 1)
    return {"free": ~infl, "res": meta["resolution"], "origin": meta["origin"][:2], "h": h}


def _cell(m, p):
    return (m["h"] - 1 - int(round((p[1] - m["origin"][1]) / m["res"])), int(round((p[0] - m["origin"][0]) / m["res"])))


def _pt(m, c):
    return np.array([c[1] * m["res"] + m["origin"][0], (m["h"] - 1 - c[0]) * m["res"] + m["origin"][1]])


def plan(start_xy, goal_xy, m=None):
    m = m or load_map()
    free = m["free"]
    s, g = _cell(m, start_xy), _cell(m, goal_xy)
    if not free[s] or not free[g]:
        raise ValueError(f"start {start_xy} or goal {goal_xy} is not free in the inflated map")
    nb = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1), (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]
    openq = [(0.0, s)]; came = {s: None}; cost = {s: 0.0}
    while openq:
        _, c = heapq.heappop(openq)
        if c == g:
            break
        for dy, dx, w in nb:
            n = (c[0] + dy, c[1] + dx)
            if not (0 <= n[0] < free.shape[0] and 0 <= n[1] < free.shape[1]) or not free[n]:
                continue
            nc = cost[c] + w
            if nc < cost.get(n, 1e18):
                cost[n] = nc; came[n] = c
                heapq.heappush(openq, (nc + math.hypot(n[0] - g[0], n[1] - g[1]), n))
    if g not in came:
        raise ValueError("no path")
    cells = [g]
    while came[cells[-1]] is not None:
        cells.append(came[cells[-1]])
    cells = cells[::-1]

    def los(a, b):
        k = int(max(abs(a[0] - b[0]), abs(a[1] - b[1]))) + 1
        for t in np.linspace(0, 1, k + 1):
            if not free[int(round(a[0] + t * (b[0] - a[0]))), int(round(a[1] + t * (b[1] - a[1])))]:
                return False
        return True
    out = [cells[0]]; i = 0
    while i < len(cells) - 1:
        j = len(cells) - 1
        while j > i + 1 and not los(cells[i], cells[j]):
            j -= 1
        out.append(cells[j]); i = j
    pts = [_pt(m, c) for c in out]
    pts[0], pts[-1] = np.asarray(start_xy, float), np.asarray(goal_xy, float)
    return np.array(pts)


class PurePursuit:
    """(vx, wz) along a polyline: turn in place above `turn_in_place_deg`, slow down for heading error and at the goal."""

    def __init__(self, path, v_max=0.3, lookahead=0.45, k_yaw=1.2, wz_max=0.5, turn_in_place_deg=35.0, goal_tol=0.10):
        self.path = np.asarray(path, float)
        self.v_max, self.L, self.k, self.wz_max = v_max, lookahead, k_yaw, wz_max
        self.turn_deg, self.goal_tol = turn_in_place_deg, goal_tol
        self.seg = 0
        self.done = False

    def step(self, xy, yaw):
        xy = np.asarray(xy, float)
        P = self.path
        goal = P[-1]
        if np.linalg.norm(goal - xy) < self.goal_tol:
            self.done = True
            return 0.0, 0.0
        # advance segment index to the closest point ahead
        while self.seg < len(P) - 2:
            a, b = P[self.seg], P[self.seg + 1]
            t = np.clip((xy - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1)
            if t >= 1.0 - 1e-6 or np.linalg.norm(b - xy) < self.L * 0.5:
                self.seg += 1
            else:
                break
        a, b = P[self.seg], P[self.seg + 1]
        t = np.clip((xy - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1)
        proj = a + t * (b - a)
        # look-ahead point along the remaining path
        rem, pt, i, cur = self.L, proj, self.seg, proj
        while rem > 0 and i < len(P) - 1:
            d = np.linalg.norm(P[i + 1] - cur)
            if d >= rem:
                pt = cur + (P[i + 1] - cur) * (rem / max(d, 1e-9)); break
            rem -= d; cur = P[i + 1]; i += 1; pt = cur
        err = math.atan2(pt[1] - xy[1], pt[0] - xy[0]) - yaw
        err = math.atan2(math.sin(err), math.cos(err))
        wz = float(np.clip(self.k * err, -self.wz_max, self.wz_max))
        if abs(math.degrees(err)) > self.turn_deg:
            return 0.0, wz
        dist = np.linalg.norm(goal - xy)
        vx = self.v_max * max(0.0, math.cos(err)) ** 2 * min(1.0, dist / 0.6)
        return float(vx), wz
