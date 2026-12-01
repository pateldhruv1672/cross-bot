"""In-process Go2 café controller for the ONE-process café host (crossbot/agents/team/LIVE_CAFE.md, core/cafe_host.py).

    --bind go2=go2_customer=crossbot.robots.go2.cafe_controller:go2[?{"vlm": "cosmos", "max_views": 5}]
    --scenario crossbot.robots.go2.cafe_scenario:customer_arrival          (host-side customer, scoring truth only)

Split from tools/e2e/go2_customer_executor.py (kept unchanged as the standalone baseline). The host owns SimulationApp, the
coffee_lab stage, PhysX and recording; this module only attaches to the Go2 that coffee_lab.usda already contains.

What the robot uses, and where it comes from (every result lists it in measured.inputs and fallbacks):
  * OBSERVED (counts as exploration): an occupancy grid built ONLY from the Go2 head D435i depth (ray carving with
    log-odds; floor rays mark free, 0.08-0.6 m returns mark obstacles, > 0.5 m returns mark view occluders); explored
    coverage of a region = fraction of its cells this robot has observed. People: SAM 3 'person' masks confirmed by a VLM
    point + aligned depth -> 3D. Tables: SAM 3 'table' masks + depth (top surface 0.55-0.95 m) -> observed table position.
  * LAYOUT PRIOR (labelled 'layout', never counted as explored, never a people fact): the Nav2 occupancy map and the
    semantic regions / seats / table ids / docks of envs/coffee_lab/maps. Used to plan paths (with the observed obstacles),
    to name regions, to give an observed table its pack id, and as a fallback table label when no table was observed.
  * FALLBACK F7: base pose from the simulator (no odometry / localisation stack yet).
  * Identity is NOT decided here: persons are anonymous (identity_owner go2_team); the Go2 team's customer-memory agent
    decides who is who. No registry, no arrival id, no layout people, no scenario ids.
Simulator truth (people prims) goes only to <exec>/scoring/<seq>.json for evaluation, never into the result.

Contract: setup(stage, world, lab_frame), start(cmd) -> None | res, step(sim_t, dt) -> None | res (non-blocking: SAM 3 /
VLM / depth processing run on a worker thread while the robot holds still), cameras(), stop(), ready(), entities().
Physics-rate control (policy 50 Hz, actuator torques every PhysX step) runs from host.on_physics(cb).
"""
from __future__ import annotations

import base64
import heapq
import json
import math
import os
import re
import sys
import threading
import time
import traceback
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[3]
ROBOT, EXECUTOR = "go2", "go2_customer"
SKILLS = ("survey", "navigate_to", "look_around", "advance")
GO2_ROOT = "/World/Robots/go2/robot"
POSE_SOURCE = "physics: simulator base pose (F7 localisation fallback; no odometry stack)"   # 'physics' => never a perceived pose
F7 = {"id": "F7", "where": "go2 cafe controller localisation",
      "why": "base pose for navigation and back-projection comes from the simulator (no odometry/localisation stack yet)"}
LDOCK = {"id": "L-DOCK", "where": "go2 leg-inertial odometry initialisation",
         "why": "odometry starts at the mapped go2_dock pose (layout prior); afterwards only joint encoders + IMU"}
GO2OBS = {"id": "GO2-OBS", "where": "go2 locomotion policy observation",
          "why": "base linear/angular velocity and gravity direction from the simulator root state (IMU/estimator stand-in)"}
POSE_SOURCE_LEG = "leg-inertial odometry (joint encoders + IMU) corrected by depth odometry, started at the mapped dock pose"
L1 = {"id": "L1", "where": "go2 cafe controller planning",
      "why": "layout prior (Nav2 map + semantic regions/seats/table ids) used for paths, view targets and names; not counted as explored"}
UNKNOWN, FREE, OCCUPIED = 0, 1, 2


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _r(v, n=3):
    return [round(float(x), n) for x in v]


def _jdump(path, obj) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    os.replace(tmp, path)


# ============================================================================================ layout prior (labelled)
class MapPrior:
    """LAYOUT PRIOR: Nav2 occupancy map + semantic regions, seats, tables, docks. People entries (semantic 'people',
    seats' 'occupied_by', layout 'people') are never read."""

    def __init__(self, maps_dir=None, inflate_m: float = 0.35):
        import cv2
        import yaml
        d = Path(maps_dir or REPO / "envs" / "coffee_lab" / "maps")
        y = yaml.safe_load((d / "coffee_lab.yaml").read_text(encoding="utf-8"))
        img = cv2.imread(str(d / y["image"]), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(d / y["image"])
        if img.ndim == 3:
            img = img[..., 0]
        self.res, self.ox, self.oy = float(y["resolution"]), float(y["origin"][0]), float(y["origin"][1])
        self.H, self.W = img.shape[:2]
        self.free = img > 250                              # trinary map: 254 free, 0 occupied, 205 unknown
        self.inflate_m = inflate_m
        k = int(math.ceil(inflate_m / self.res))
        self.disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        self.blocked = cv2.dilate((~self.free).astype(np.uint8), self.disk) > 0
        sem = json.loads((d / "coffee_lab_semantic.json").read_text(encoding="utf-8"))
        self.seats = [{"id": s["id"], "table": s.get("table"), "pos": np.array(s["pos"][:2], float)} for s in sem["seats"]]
        self.tables = {t["id"]: {"centre": np.array(t["centre"][:2], float), "size": list((t.get("size") or [1.0, 1.0])[:2]),
                                 "yaw_deg": float(t.get("yaw_deg", 0.0))} for t in sem["delivery_tables"]}
        self.regions = {k: [float(v) for v in b] for k, b in (sem.get("regions") or {}).items()}
        self.docks = {d_["id"]: d_ for d_ in sem.get("docks", [])}
        self.source = f"layout: {d / 'coffee_lab.yaml'} + coffee_lab_semantic.json (static prior)"
        self.occlude = self._occluders()

    def rc(self, x, y):
        return int(self.H - 1 - math.floor((y - self.oy) / self.res)), int(math.floor((x - self.ox) / self.res))

    def rc_arr(self, P):
        rr = (self.H - 1 - np.floor((P[..., 1] - self.oy) / self.res)).astype(np.int64)
        cc = np.floor((P[..., 0] - self.ox) / self.res).astype(np.int64)
        return rr, cc

    def xy(self, r, c):
        return np.array([self.ox + (c + 0.5) * self.res, self.oy + (self.H - 1 - r + 0.5) * self.res])

    def inb(self, r, c):
        return 0 <= r < self.H and 0 <= c < self.W

    def region_of(self, xy):
        for k, b in self.regions.items():
            if b[0] <= xy[0] <= b[2] and b[1] <= xy[1] <= b[3]:
                return k
        return None

    def region_mask(self, rid):
        b = self.regions[rid]
        r0, c0 = self.rc(b[0], b[3]); r1, c1 = self.rc(b[2], b[1])
        m = np.zeros((self.H, self.W), bool)
        m[max(r0, 0):min(r1, self.H - 1) + 1, max(c0, 0):min(c1, self.W - 1) + 1] = True
        return m

    def _occluders(self):
        """Prior cells that block a 0.3 m-high camera: occupied cells except table tops and chairs (a seated torso shows over them)."""
        import cv2
        occ = ~self.free
        low = np.zeros(occ.shape, np.uint8)
        for t in self.tables.values():
            (cx, cy), (sx, sy), a = t["centre"], t["size"], math.radians(t["yaw_deg"])
            hx = (abs(sx * math.cos(a)) + abs(sy * math.sin(a))) / 2 + 0.15; hy = (abs(sx * math.sin(a)) + abs(sy * math.cos(a))) / 2 + 0.15
            r0, c0 = self.rc(cx - hx, cy + hy); r1, c1 = self.rc(cx + hx, cy - hy)
            low[max(r0, 0):r1 + 1, max(c0, 0):c1 + 1] = 1
        for s in self.seats:
            r, c = self.rc(*s["pos"]); cv2.circle(low, (c, r), int(0.4 / self.res), 1, -1)
        return occ & (low == 0)

    def nearest_seat(self, xy):
        s = min(self.seats, key=lambda s: float(np.linalg.norm(s["pos"] - xy)))
        return s, float(np.linalg.norm(s["pos"] - xy))

    def nearest_table(self, xy):
        tid = min(self.tables, key=lambda k: float(np.linalg.norm(self.tables[k]["centre"] - xy)))
        return tid, float(np.linalg.norm(self.tables[tid]["centre"] - xy))


# ============================================================================================ observed map (exploration)
class ObservedMap:
    """What THIS robot has seen with its head depth camera, on the prior's grid geometry (geometry only, no prior content).
    Log-odds per cell for the navigation band; view occluders (> 0.5 m) accumulate separately. 'observed' = touched by a ray."""

    L_HIT, L_MISS, L_MIN, L_MAX, L_OCC, L_FREE = 0.85, -0.4, -2.0, 3.5, 0.7, -0.35

    def __init__(self, prior: MapPrior):
        self.p = prior
        self.L = np.zeros((prior.H, prior.W), np.float32)
        self.seen = np.zeros((prior.H, prior.W), bool)
        self.occl = np.zeros((prior.H, prior.W), np.int32)
        self.frames = 0
        self.points = 0

    def integrate(self, origin, P) -> Dict[str, int]:
        """origin: sensor position (3,), P: (N, 3) world points from one depth frame (people already removed when known)."""
        if P is None or not len(P):
            return {"rays": 0}
        p = self.p
        o = np.asarray(origin, float)
        floor = P[P[:, 2] < 0.05]
        obst = P[(P[:, 2] > 0.08) & (P[:, 2] < 0.6)]
        high = P[P[:, 2] > 0.5]
        # free carving: rays to floor points (whole ray) and to obstacle points (stop 0.1 m short); low rays only
        miss = np.zeros((p.H, p.W), np.int32)
        for Q, short in ((floor, 0.0), (obst, 0.1)):
            if not len(Q):
                continue
            if len(Q) > 3000:
                Q = Q[np.random.default_rng(self.frames).choice(len(Q), 3000, replace=False)]
            D = Q[:, :2] - o[None, :2]
            L = np.linalg.norm(D, axis=1)
            n = max(2, int(np.ceil(L.max() / (0.5 * p.res))) + 1)
            s = np.linspace(0.0, 1.0, n)[None, :]
            frac = np.clip((L[:, None] * s - short) / np.maximum(L[:, None], 1e-6), 0.0, 1.0)
            pts = o[None, None, :2] + D[:, None, :] * frac[..., None]
            rr, cc = p.rc_arr(pts)
            ok = (rr >= 0) & (rr < p.H) & (cc >= 0) & (cc < p.W)
            np.add.at(miss, (rr[ok], cc[ok]), 1)
        hit = np.zeros((p.H, p.W), np.int32)
        if len(obst):
            rr, cc = p.rc_arr(obst)
            ok = (rr >= 0) & (rr < p.H) & (cc >= 0) & (cc < p.W)
            np.add.at(hit, (rr[ok], cc[ok]), 1)
        hit_c = hit >= 3
        miss_c = (miss > 0) & ~hit_c
        self.L[hit_c] = np.minimum(self.L[hit_c] + self.L_HIT, self.L_MAX)
        self.L[miss_c] = np.maximum(self.L[miss_c] + self.L_MISS, self.L_MIN)
        self.seen |= hit_c | miss_c
        if len(high):
            rr, cc = p.rc_arr(high)
            ok = (rr >= 0) & (rr < p.H) & (cc >= 0) & (cc < p.W)
            hh = np.zeros((p.H, p.W), np.int32); np.add.at(hh, (rr[ok], cc[ok]), 1)
            self.occl += (hh >= 3).astype(np.int32)
            self.seen |= hh >= 3
        self.frames += 1; self.points += int(len(P))
        return {"rays": int(len(floor) + len(obst)), "hit_cells": int(hit_c.sum()), "free_cells": int(miss_c.sum())}

    def state(self):
        s = np.zeros(self.L.shape, np.uint8)
        s[self.seen & (self.L <= self.L_OCC)] = FREE
        s[self.seen & (self.L > self.L_OCC)] = OCCUPIED
        return s

    def obstacles(self):
        return self.seen & (self.L > self.L_OCC)

    def occluders(self):
        return self.occl >= 2

    def coverage(self, rid) -> float:
        m = self.p.region_mask(rid)
        return round(float((self.seen & m).sum()) / max(1, int(m.sum())), 3)

    def summary(self, regions=None) -> Dict[str, Any]:
        st = self.state()
        out = {"source": "go2 head D435i depth only (ray carving, log-odds); layout prior not included",
               "cell_m": self.p.res, "frames": self.frames, "observed_cells": int(self.seen.sum()),
               "free_cells": int((st == FREE).sum()), "obstacle_cells": int((st == OCCUPIED).sum()),
               "occluder_cells": int(self.occluders().sum()), "observed_area_m2": round(float(self.seen.sum()) * self.p.res ** 2, 2)}
        out["coverage"] = {r: self.coverage(r) for r in (regions or self.p.regions)}
        return out

    def save(self, d, tag) -> Dict[str, str]:
        import cv2
        d = Path(d); d.mkdir(parents=True, exist_ok=True)
        st = self.state()
        img = np.full(st.shape, 205, np.uint8); img[st == FREE] = 254; img[st == OCCUPIED] = 0
        png, npz = d / f"observed_{tag}.png", d / f"observed_{tag}.npz"
        cv2.imwrite(str(png), img)
        np.savez_compressed(str(npz), logodds=self.L, seen=self.seen, occluders=self.occl, res=self.p.res, origin=[self.p.ox, self.p.oy])
        return {"png": str(png), "npz": str(npz)}


# ============================================================================================ planning (prior + observed)
class Planner:
    """Paths: A* on prior-blocked | inflated observed obstacles | inflated people. Views: next-best-view toward the region
    cells NOT yet observed (exploration) plus mapped seats (layout prior, labelled)."""

    def __init__(self, prior: MapPrior, obs: ObservedMap, hfov_deg: float):
        self.p, self.o, self.hfov = prior, obs, hfov_deg

    def blocked(self, people_xy=(), radius=0.30):
        # people keep the robot centre >= clearance (0.5 m) + person radius (0.25 m) + own pose sigma away: radius is passed by
        # the caller as that total minus the map inflation (people_radius())
        import cv2
        b = self.p.blocked.copy()
        ob = self.o.obstacles()
        if ob.any():
            b |= cv2.dilate(ob.astype(np.uint8), self.p.disk) > 0
        k = int(math.ceil((radius + self.p.inflate_m) / self.p.res))
        bu = b.view(np.uint8)
        for x, y in people_xy:
            r, c = self.p.rc(x, y); cv2.circle(bu, (c, r), k, 1, -1)
        return b

    def astar(self, start_xy, goal_xy, people_xy=(), people_radius=0.30):
        B = self.blocked(people_xy, people_radius); p = self.p
        ok = lambda r, c: p.inb(r, c) and not B[r, c]

        def near(r, c, R=20):
            if ok(r, c):
                return r, c
            for d in range(1, R):
                for dr in range(-d, d + 1):
                    for dc in ((-d, d) if abs(dr) != d else range(-d, d + 1)):
                        if ok(r + dr, c + dc):
                            return r + dr, c + dc
            return None
        s, g = near(*p.rc(*start_xy)), near(*p.rc(*goal_xy))
        if s is None or g is None:
            return None
        h = lambda q: math.hypot(q[0] - g[0], q[1] - g[1])
        openq = [(h(s), 0.0, s)]; came = {s: None}; cost = {s: 0.0}
        steps = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
        while openq:
            _, gc, q = heapq.heappop(openq)
            if q == g:
                break
            if gc > cost.get(q, 1e18):
                continue
            for dr, dc, w in steps:
                n_ = (q[0] + dr, q[1] + dc)
                if not ok(*n_):
                    continue
                nc = gc + w
                if nc < cost.get(n_, 1e18):
                    cost[n_] = nc; came[n_] = q; heapq.heappush(openq, (nc + h(n_), nc, n_))
        if g not in came:
            return None
        cells = [g]
        while came[cells[-1]] is not None:
            cells.append(came[cells[-1]])
        cells.reverse()

        def line_ok(a, b):
            n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + 1
            return all(ok(int(round(a[0] + (b[0] - a[0]) * i / n)), int(round(a[1] + (b[1] - a[1]) * i / n))) for i in range(n + 1))
        pts = [cells[0]]; i = 0
        while i < len(cells) - 1:
            j = len(cells) - 1
            while j > i + 1 and not line_ok(cells[i], cells[j]):
                j -= 1
            pts.append(cells[j]); i = j
        return [p.xy(*q) for q in pts[1:]], cost[g] * p.res

    def los(self, C, T_, skip_end=0.35, n=48):
        p = self.p
        occl = p.occlude | self.o.occluders()
        t = np.linspace(0.0, 1.0, n)[None, None, :, None]
        D = T_[None, :, :] - C[:, None, :]
        L = np.linalg.norm(D, axis=2)
        P = C[:, None, None, :] + D[:, :, None, :] * t
        rr, cc = p.rc_arr(P)
        inb = (rr >= 0) & (rr < p.H) & (cc >= 0) & (cc < p.W)
        hit = np.zeros(rr.shape, bool); hit[inb] = occl[rr[inb], cc[inb]]
        near_end = (L[:, :, None] * (1.0 - t[..., 0])) < skip_end
        return ~(hit & ~near_end).any(axis=2)

    def seats_seen_from(self, pose, rng=(0.6, 4.0)):
        """Indices of mapped seats inside the head camera's FOV, range and line of sight from pose [x, y, yaw]."""
        Ts = np.array([s["pos"] for s in self.p.seats], float)
        C0 = np.array([pose[:2]], float); dv = Ts - C0; dist = np.linalg.norm(dv, axis=1); bear = np.arctan2(dv[:, 1], dv[:, 0])
        infov = (np.abs((bear - pose[2] + np.pi) % (2 * np.pi) - np.pi) < math.radians(self.hfov / 2 - 4)) & (dist > rng[0]) & (dist < rng[1])
        return set(int(k) for k in np.nonzero(infov & self.los(C0, Ts)[0])[0])

    def reachable(self, start_xy, B):
        """Cells connected to the robot's start through unblocked cells (8-connectivity) on mask B, the same mask A* uses.
        The start cell itself may sit inside an inflated obstacle or person disk: the nearest free cell within 1 m stands in,
        as in astar(). None if there is no free cell near the start."""
        import cv2
        p = self.p
        r0, c0 = p.rc(*start_xy)
        free = (~B).astype(np.uint8)
        s = None
        for d in range(0, int(1.0 / p.res) + 1):
            rs, cs = np.mgrid[r0 - d:r0 + d + 1, c0 - d:c0 + d + 1]
            ok = (rs >= 0) & (cs >= 0) & (rs < p.H) & (cs < p.W)
            rs, cs = rs[ok], cs[ok]
            hit = free[rs, cs] > 0
            if hit.any():
                s = (int(rs[hit][0]), int(cs[hit][0])); break
        if s is None:
            return None
        _, lab = cv2.connectedComponents(free, connectivity=8)
        return lab == lab[s]

    def next_views(self, regions, start_xy, people_xy=(), k=1, rng=(1.0, 4.0), min_clear=0.65, seat_weight=3.0, seats_done=(),
                   people_radius=0.30):
        """Greedy next-best views: region cells NOT yet observed (exploration, weight 1) + mapped seats not yet looked at in
        this survey (people move, so every survey re-checks seats; layout prior, weight seat_weight). Returns (views, info)."""
        import cv2
        p, o = self.p, self.o
        T_, W_, kind = [], [], []
        for rid in regions:
            b = p.regions[rid]
            for x in np.arange(b[0] + 0.2, b[2], 0.4):
                for y in np.arange(b[1] + 0.2, b[3], 0.4):
                    r, c = p.rc(x, y)
                    if p.inb(r, c) and not o.seen[r, c] and p.free[r, c]:
                        T_.append([x, y]); W_.append(1.0); kind.append("unobserved")
            for si, s in enumerate(p.seats):
                if si not in seats_done and b[0] <= s["pos"][0] <= b[2] and b[1] <= s["pos"][1] <= b[3]:
                    T_.append(list(s["pos"])); W_.append(seat_weight); kind.append("seat (layout prior)")
        if not T_:
            return [], {"error": "no targets", "regions": regions}
        T_, W_ = np.array(T_, float), np.array(W_, float)
        # e2ediag_2b: views were chosen on blocked(people) with the default 0.30 m radius and without checking that the robot can
        # reach them, so A* then failed 'no path' on every view. Same mask as A* (people_radius), and only cells in the robot's
        # connected component.
        B = self.blocked(people_xy, people_radius)
        R = self.reachable(start_xy, B)
        if R is None:
            return [], {"error": "no free cell within 1 m of the robot on the planning mask", "regions": list(regions)}
        clear = cv2.distanceTransform((p.free & ~o.obstacles()).astype(np.uint8), cv2.DIST_L2, 5) * p.res     # room to turn and leave
        cands = []
        for rid in regions:
            b = p.regions[rid]
            for x in np.arange(b[0] - 1.0, b[2] + 1.0, 0.3):
                for y in np.arange(b[1] - 1.0, b[3] + 1.0, 0.3):
                    r, c = p.rc(x, y)
                    if p.inb(r, c) and not B[r, c] and R[r, c] and clear[r, c] >= min_clear:
                        cands.append(p.xy(r, c))
        if not cands:
            return [], {"error": "no reachable viewpoint candidates (none connected to the robot's position on the planning mask)",
                        "regions": list(regions)}
        C = np.array(cands)
        d = np.linalg.norm(T_[None] - C[:, None], axis=2)
        bear = np.arctan2(T_[None, :, 1] - C[:, None, 1], T_[None, :, 0] - C[:, None, 0])
        yaws = np.radians(np.arange(0, 360, 30))
        half = math.radians(self.hfov / 2 - 4)
        vis = (np.abs((bear[:, None, :] - yaws[None, :, None] + np.pi) % (2 * np.pi) - np.pi) < half) & ((d > rng[0]) & (d < rng[1]))[:, None, :]
        vis &= self.los(C, T_)[:, None, :]
        seen = np.zeros(len(T_), bool); cur = np.array(start_xy, float); views = []
        for _ in range(k):
            gain = ((vis & ~seen[None, None, :]) * W_[None, None, :]).sum(2)
            score = gain - 0.4 * np.linalg.norm(C - cur, axis=1)[:, None]
            i, j = np.unravel_index(int(np.argmax(score)), score.shape)
            if gain[i, j] < 2.0:
                break
            views.append({"xy": _r(C[i]), "yaw_deg": float(math.degrees(yaws[j])), "gain": round(float(gain[i, j]), 1)})
            seen |= vis[i, j]; cur = C[i]
        info = {"regions": list(regions), "targets_unobserved": int(sum(1 for x in kind if x == "unobserved")),
                "targets_seats_prior": int(sum(1 for x in kind if x != "unobserved")), "candidates": int(len(C)),
                "objective": "unobserved region cells (observed map) + mapped seats (layout prior, weight %.1f)" % seat_weight}
        return views, info


# ============================================================================================ perception (worker thread)
from .live_perception import Sam3Busy, Sam3Scheduler, PersonTracker, ValidationQueue, assign_table   # noqa: E402  (livePerception)


class Perceiver:
    """SAM 3 masks + VLM pointing/description. Runs ONLY on the controller's worker thread (SAM 3 serves one client)."""

    def __init__(self, vlm: str = "cosmos", sam3_ports=(18742, 18741), require_vlm: bool = True, segment=None, points=None, describe=None):
        self.vlm, self.ports, self.require_vlm = vlm, list(sam3_ports), require_vlm
        self.seg, self.port, self.err = None, None, None
        self.key = ""
        envf = Path(os.path.expanduser("~/.config/crossbot/vllm.env"))
        for line in (envf.read_text().splitlines() if envf.exists() else []):
            k, _, v = line.partition("=")
            if "KEY" in k.upper() and v.strip():
                self.key = v.strip().strip('"')
        self.cosmos_url = os.environ.get("CROSSBOT_COSMOS_URL", "http://127.0.0.1:8001").rstrip("/")
        self.qwen_url = os.environ.get("CROSSBOT_QWEN_URL", "http://127.0.0.1:8002").rstrip("/")
        self.qwen_model = os.environ.get("CROSSBOT_QWEN_MODEL", "qwen3.5-35b-a3b")
        self._segment, self._points, self._describe = segment, points, describe      # injectable (CPU plumbing check)
        # Cosmos pointing: a points answer is < 150 tokens. go2team_1 view 2: one request generated ~90 s at 14 tok/s alone on the
        # server (no queue), i.e. a runaway answer under max_tokens 2000. Bounded attempts; the retry adds a repetition penalty.
        self.cosmos_attempts = ((256, 40.0, None), (160, 30.0, {"repetition_penalty": 1.1}))
        self.last_finish = None
        self._validate = None                     # injectable Cosmos validation (offline replays)
        # livePerception: ONE SAM 3 client per robot (the server serves one client). Every call goes through the scheduler's
        # owner thread: scan > walking safety check / re-anchoring > live check, latest live frame wins. Blocking callers wait
        # at most sam3_lock_wait_s (the longest one call can last, with its retry).
        self.sam3_lock_wait_s = 2 * (self.sam3_connect_s + self.sam3_call_s) + 5.0
        self.sched = Sam3Scheduler(self._segment_call)
        self.done_t: Dict[str, float] = {}

    # ---- SAM 3
    # Sam3Client now connects per request with its own connect/read deadlines (the server serves ONE client at a time, so a held
    # connection monopolised it). The thread deadlines below stay as a second guard. e2ediag_1 history: with
    # the server held by another connection the handshake blocked for minutes, the single perception worker stalled and every
    # survey view hit 'perception worker > 180 s'. Every SAM 3 call now runs under a deadline in its own thread; on expiry the
    # connection is closed and dropped, so the worker returns an error instead of hanging.
    sam3_connect_s, sam3_call_s = 15.0, 25.0

    def _deadline(self, fn, secs, what):
        box = {}

        def run():
            try:
                box["v"] = fn()
            except BaseException as e:
                box["e"] = e
        th = threading.Thread(target=run, daemon=True, name="go2-sam3-call")
        th.start(); th.join(secs)
        if th.is_alive():
            conn = getattr(self.seg, "conn", None)
            try:
                if conn is not None:
                    conn.close()
            except Exception:
                pass
            self.seg = None
            raise TimeoutError(f"{what}: no answer in {secs:.0f} s (the SAM 3 server serves one client at a time; another client may hold it)")
        if "e" in box:
            raise box["e"]
        return box["v"]

    def connect(self) -> bool:
        if self._segment is not None:
            self.port = "injected"; return True
        from crossbot.perception.sam3_client import Sam3Client
        kf = Path(os.path.expanduser("~/.config/crossbot/sam3_server.key"))
        key = os.environ.get("SAM3_SERVER_KEY") or (kf.read_text().strip() if kf.exists() else "")
        errs = []
        for port in self.ports:
            try:
                self.seg = self._deadline(lambda: Sam3Client(port, key=key, timeout_s=8.0, connect_timeout_s=6.0, read_timeout_s=20.0),
                                          self.sam3_connect_s, f"SAM 3 connect :{port}")
                self.port, self.err = port, None
                return True
            except Exception as e:
                errs.append(f":{port} {type(e).__name__}: {e}")
        self.err = "SAM 3 unavailable: " + "; ".join(errs)
        return False

    def segment(self, rgb, concepts, blocking: bool = True, kind: Optional[str] = None):
        """One SAM 3 request through the scheduler. kind: scan / walk / anchor (blocking callers) or live (lowest priority,
        latest frame wins: raises Sam3Busy when a newer frame replaced it). blocking=False is a live request with one attempt."""
        kind = kind or ("scan" if blocking else "live")
        fut = self.sched.submit(rgb, concepts, kind=kind, retry=blocking)
        try:
            return fut.result(timeout=self.sam3_lock_wait_s)
        except TimeoutError:
            raise TimeoutError(f"SAM 3 request ({kind}) not answered in {self.sam3_lock_wait_s:.1f} s")
        finally:
            self.done_t[kind] = time.time()          # when a request of this kind last finished (the camera agent defers to scans)

    def reset_sam3(self, why: str = "") -> Optional[dict]:
        """A worker outlived its deadline: fail the in-flight SAM 3 call for its caller and start a fresh scheduler owner thread
        (drops the connection; the next call reconnects). Returns the abandoned call (kind, age) or None."""
        b = self.sched.reset(why)
        self.seg = None
        return b

    def _segment_call(self, rgb, concepts, retry: bool = True):
        """Runs ONLY on the scheduler's owner thread."""
        if self._segment is not None:
            return self._segment(rgb, concepts)
        if self.seg is None and not self.connect():
            raise RuntimeError(self.err)
        try:
            seg = self.seg
            return self._deadline(lambda: seg.segment(rgb, concepts), self.sam3_call_s, f"SAM 3 segment :{self.port}")
        except Exception:
            self.seg = None
            if not retry:                              # non-blocking person check: one attempt, the lock is not held for a retry
                raise
            if not self.connect():
                raise RuntimeError(self.err)
            seg = self.seg
            return self._deadline(lambda: seg.segment(rgb, concepts), self.sam3_call_s, f"SAM 3 segment :{self.port}")

    # ---- VLM
    def _chat(self, url, model, content, max_tokens, timeout, thinking_off=False, extra=None):
        body = {"model": model, "temperature": 0, "max_tokens": max_tokens, "messages": [{"role": "user", "content": content}]}
        if thinking_off:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        body.update(extra or {})
        req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
        ch = json.load(urllib.request.urlopen(req, timeout=timeout))["choices"][0]
        m, self.last_finish = ch["message"], ch.get("finish_reason")
        txt = " ".join(str(m.get(k) or "") for k in ("content", "reasoning_content", "reasoning")).strip()
        return txt.split("</think>")[-1].strip() if "</think>" in txt else txt

    def _img(self, rgb, fmt=".jpg"):
        import cv2
        ok, buf = cv2.imencode(fmt, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        return {"type": "image_url", "image_url": {"url": f"data:image/{fmt[1:]};base64," + base64.b64encode(buf.tobytes()).decode()}}

    def points(self, rgb):
        """-> (pixel points or None, attrs per point, note)."""
        if self._points is not None:
            return self._points(rgb)
        if self.vlm == "none":              # SAM 3 + depth only (fallback V0 with require_vlm off): no VLM call, no timeout per view
            return None, [], "VLM off (vlm=none)"
        h, w = rgb.shape[:2]
        try:
            if self.vlm == "qwen":
                q = ('List every person (a human, not a robot) in this image as JSON only: [{"point_2d": [x, y], "posture": "sitting|standing|walking", '
                     '"appearance": "short description of clothing and hair"}] with x, y the torso centre. Answer [] if there is no person.')
                txt = self._chat(self.qwen_url, self.qwen_model, [self._img(rgb), {"type": "text", "text": q}], 500, 60, thinking_off=True)
                s_, e_ = txt.find("["), txt.rfind("]")
                items = json.loads(txt[s_:e_ + 1]) if s_ >= 0 else []
                pts, attrs = [], []
                for it in items if isinstance(items, list) else []:
                    pt = (it.get("point_2d") or it.get("point")) if isinstance(it, dict) else None
                    if pt and len(pt) >= 2:
                        p_ = (float(pt[0]) / 1000 * w, float(pt[1]) / 1000 * h)
                        if all(abs(p_[0] - a) + abs(p_[1] - b) > 8 for a, b in pts):
                            pts.append(p_); attrs.append({"posture": it.get("posture"), "appearance": it.get("appearance")})
                return pts, attrs, txt[-200:]
            q = ('Point to every person (a human, not a robot) in the image. Answer only JSON: {"points": [[x, y], ...]} with x, y in '
                 '0-1000 normalised image coordinates. If there is no person answer {"points": []}.')
            img, notes = self._img(rgb, ".png"), []
            for k_, (mt_, to_, ex_) in enumerate(self.cosmos_attempts):
                try:
                    txt = self._chat(self.cosmos_url, "cosmos-reason2-8b", [img, {"type": "text", "text": q}], mt_, to_, extra=ex_)
                except Exception as e:
                    notes.append(f"try {k_ + 1}: {type(e).__name__}: {str(e)[:80]}"); continue
                pts = []
                for xs, ys in re.findall(r"\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]", txt):
                    p_ = (float(xs) / 1000 * w, float(ys) / 1000 * h)
                    if all(abs(p_[0] - a) + abs(p_[1] - b) > 8 for a, b in pts):
                        pts.append(p_)
                cut = self.last_finish == "length"
                if cut and not pts:
                    notes.append(f"try {k_ + 1}: answer cut at {mt_} tokens with no point"); continue
                tag = (f" [cut at {mt_} tokens; points parsed]" if cut else "") + (f" [after {'; '.join(notes)}]" if notes else "")
                return pts, [{} for _ in pts], txt[-160:] + tag
            return None, [], "error: " + "; ".join(notes)
        except Exception as e:
            return None, [], f"error: {type(e).__name__}: {str(e)[:140]}"

    def validate(self, crop) -> Dict[str, Any]:
        """livePerception: Cosmos question about one tracked person's crop -> {"state": confirmed|rejected|unclear, "posture",
        "appearance", "why", "model"}. Never called from the control loop (validation worker only)."""
        if self._validate is not None:
            return self._validate(crop)
        q = ('Is there a real human person (not a robot, statue or picture) in this image? Answer only JSON: {"person": true|false, '
             '"posture": "sitting|standing|walking|unknown", "appearance": "short description of clothing and hair", "why": "<short>"}')
        url = os.environ.get("CROSSBOT_COSMOS_VALIDATE_URL", self.cosmos_url).rstrip("/")
        model = os.environ.get("CROSSBOT_COSMOS_VALIDATE_MODEL", "cosmos-reason2-8b")
        txt = self._chat(url, model, [self._img(crop, ".png"), {"type": "text", "text": q}], 160, 40)
        s_, e_ = txt.find("{"), txt.rfind("}")
        try:
            a = json.loads(txt[s_:e_ + 1]) if s_ >= 0 else {}
        except Exception:
            a = {}
        p_ = a.get("person")
        st = "confirmed" if p_ is True else ("rejected" if p_ is False else "unclear")
        post = str(a.get("posture") or "").lower()
        return {"state": st, "posture": post if post in ("sitting", "standing", "walking") else None,
                "appearance": (str(a.get("appearance"))[:200] if a.get("appearance") else None), "why": str(a.get("why") or txt[-120:])[:160],
                "model": model}

    def describe(self, crop):
        if self._describe is not None:
            return self._describe(crop)
        q = "Describe the person in this image in one short sentence: clothing, hair, and whether they are sitting or standing. Answer with the sentence only."
        try:
            if self.vlm == "qwen":
                return self._chat(self.qwen_url, self.qwen_model, [self._img(crop), {"type": "text", "text": q}], 80, 60, thinking_off=True)[:300]
            return self._chat(self.cosmos_url, "cosmos-reason2-8b", [self._img(crop, ".png"), {"type": "text", "text": q}], 160, 40)[:300]
        except Exception as e:
            return None


def backproject(dep, K, T_wc, mask=None, stride=1):
    """Aligned depth (m) -> world points (N, 3) through the colour optical frame T_wc."""
    h, w = dep.shape
    if mask is None:
        ys, xs = np.mgrid[0:h:stride, 0:w:stride]
        z = dep[ys, xs]; m = np.isfinite(z) & (z > 0.15) & (z < 4.0)
        xs, ys, z = xs[m], ys[m], z[m]
    else:
        ys, xs = np.nonzero(mask); z = dep[ys, xs]
    X = (xs - K["cx"]) / K["fx"] * z; Y = (ys - K["cy"]) / K["fy"] * z
    return (T_wc[:3, :3] @ np.stack([X, Y, z]) + T_wc[:3, 3:4]).T


def _label(d):
    return str(getattr(d, "label", None) or getattr(d, "concept", None) or (d[0] if isinstance(d, tuple) else ""))


def scan_job(perc: Perceiver, process, K, frame, tag, ev_dir, prior: MapPrior) -> Dict[str, Any]:
    """Worker thread: one head RGB-D view -> persons, tables (positions from depth) and map points (people removed)."""
    import cv2
    t0 = time.time()
    pr = process(frame["raw"])
    rgb = pr["rgb"]; dep = pr["aligned_mm"].astype(np.float32) / 1000.0
    T_wc = frame["T_wc"]
    out = {"tag": tag, "sim_t": frame["sim_t"], "pose": frame["pose"], "dets": [], "tables": [], "evidence": []}
    ev_dir = Path(ev_dir); ev_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ev_dir / f"{tag}_rgb.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)); out["evidence"].append(str(ev_dir / f"{tag}_rgb.jpg"))
    try:
        dets = perc.segment(rgb, ["person", "table"])
        out["sam3_port"] = perc.port
    except Exception as e:
        out["error"] = f"SAM 3: {e}"; out["map_points"] = backproject(dep, K, T_wc, stride=4); out["origin"] = T_wc[:3, 3]
        return out
    pts, attrs, note = perc.points(rgb)
    out["vlm_points"] = None if pts is None else [_r(p_, 1) for p_ in pts]; out["vlm_note"] = note
    if pts is None and perc.require_vlm:
        out["error"] = f"VLM person confirmation required and unavailable: {note}"
    vis = rgb.copy()
    excl = np.zeros(dep.shape, bool)
    for k, d in enumerate(dets):
        lab = _label(d)
        mask = np.asarray(d.mask, bool)
        if lab == "person":
            excl |= cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            r = {"k": k, "score": round(float(d.score), 3), "box": _r(d.box_xyxy, 1)}
            if pts is not None:
                mk = cv2.dilate(mask.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
                inside = [j for j, (a_, b_) in enumerate(pts) if 0 <= int(b_) < mk.shape[0] and 0 <= int(a_) < mk.shape[1] and mk[int(b_), int(a_)]]
                r["vlm_confirmed"] = bool(inside)
                if inside:
                    r["vlm_posture"], r["appearance"] = attrs[inside[0]].get("posture"), attrs[inside[0]].get("appearance")
                r["accepted"] = bool(inside and d.score >= 0.35)
            else:
                r["vlm_confirmed"] = None
                r["accepted"] = bool((not perc.require_vlm) and d.score >= 0.5)
            m = mask & (dep > 0.2) & (dep < 8.0)
            if not r["accepted"] or m.sum() < 150:
                r["rejected"] = "not confirmed by a VLM point" if not r["accepted"] else "too few depth pixels"
                r["accepted"] = False; out["dets"].append(r); continue
            zm = float(np.median(dep[m])); sel = m & (np.abs(dep - zm) < 0.35)
            pw = backproject(dep, K, T_wc, mask=sel)
            pw = pw[(pw[:, 2] > 0.02) & (pw[:, 2] < 2.2)]
            if len(pw) < 100:
                r["rejected"] = "too few 3D points"; r["accepted"] = False; out["dets"].append(r); continue
            x0, y0, x1, y1 = (int(v) for v in d.box_xyxy)
            H_, W_ = rgb.shape[:2]
            r.update({"xy": _r(np.median(pw[:, :2], 0)), "z_med": round(float(np.median(pw[:, 2])), 3),
                      "z_top": round(float(np.percentile(pw[:, 2], 97)), 3), "n_points": int(len(pw)), "range_m": round(zm, 3),
                      "crop": [max(0, x0 - 20), max(0, y0 - 20), min(W_, x1 + 20), min(H_, y1 + 20)],
                      "clipped_top": bool(y0 <= 2)})                 # mask reaches the image top: the person's height is not in view
            out["dets"].append(r)
            vis[mask] = (0.55 * vis[mask] + 0.45 * np.array([255, 80, 40])).astype(np.uint8)
            cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 255, 0), 2)
        elif lab == "table":
            m = mask & (dep > 0.2) & (dep < 6.0)
            if m.sum() < 200:
                continue
            pw = backproject(dep, K, T_wc, mask=m)
            top = pw[(pw[:, 2] > 0.55) & (pw[:, 2] < 0.95)]
            if len(top) < 150:
                out["tables"].append({"k": k, "rejected": "no table-top surface in depth", "score": round(float(d.score), 3)}); continue
            c = np.median(top[:, :2], 0)
            tid, dist = prior.nearest_table(c)
            out["tables"].append({"k": k, "xy": _r(c), "z_top": round(float(np.median(top[:, 2])), 3), "n_points": int(len(top)),
                                  "score": round(float(d.score), 3), "extent_xy": _r(np.percentile(top[:, :2], 95, 0) - np.percentile(top[:, :2], 5, 0)),
                                  "mapped_id": tid if dist < 1.0 else None, "mapped_dist_m": round(dist, 3)})
            vis[mask] = (0.6 * vis[mask] + 0.4 * np.array([40, 200, 80])).astype(np.uint8)
    for a_, b_ in (pts or []):
        cv2.drawMarker(vis, (int(a_), int(b_)), (0, 255, 0), cv2.MARKER_CROSS, 22, 3)
    cv2.imwrite(str(ev_dir / f"{tag}_sam3.jpg"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)); out["evidence"].append(str(ev_dir / f"{tag}_sam3.jpg"))
    P = backproject(dep, K, T_wc, stride=4)
    hh, ww = dep.shape
    ys, xs = np.mgrid[0:hh:4, 0:ww:4]
    z = dep[ys, xs]; keep = (np.isfinite(z) & (z > 0.15) & (z < 4.0))
    out["map_points"] = P[~excl[ys, xs][keep]] if excl.any() else P
    out["origin"] = T_wc[:3, 3]
    out["rgb"] = rgb                                   # for appearance crops (dropped before the result)
    out["worker_s"] = round(time.time() - t0, 2)
    return out


def map_job(process, K, frame) -> Dict[str, Any]:
    pr = process(frame["raw"])
    dep = pr["aligned_mm"].astype(np.float32) / 1000.0
    return {"map_points": backproject(dep, K, frame["T_wc"], stride=6), "origin": frame["T_wc"][:3, 3], "sim_t": frame["sim_t"]}


def people_job(perc, process, K, frame, matcher=None, sigma=0.3, blocking=True) -> Dict[str, Any]:
    """Worker thread, during walks: SAM 3 'person' masks on the robot's own head RGB + aligned depth -> person floor positions.
    Navigation treats them as obstacles with the clearance radius (no identities, nothing written to memory)."""
    pr = process(frame["raw"])
    rgb = pr["rgb"]; dep = pr["aligned_mm"].astype(np.float32) / 1000.0
    out = {"sim_t": frame["sim_t"], "people": [], "map_points": backproject(dep, K, frame["T_wc"], stride=6), "origin": frame["T_wc"][:3, 3],
           "pose_yaw": float(frame["pose"][2])}
    try:
        dets = perc.segment(rgb, ["person"], kind="walk") if blocking else perc.segment(rgb, ["person"], blocking=False)
    except Sam3Busy as e:
        out["skipped"] = str(e)
        return out
    except Exception as e:
        out["error"] = f"SAM 3: {e}"
        return out
    import cv2
    excl = np.zeros(dep.shape, bool)
    for d in dets:
        if _label(d) == "person" and float(d.score) >= 0.5:
            excl |= cv2.dilate(np.asarray(d.mask, bool).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    if excl.any():                                   # people are planner obstacles with their own clearance, not map cells
        dep_map = np.where(excl, np.nan, dep)
        out["map_points"] = backproject(dep_map, K, frame["T_wc"], stride=6)
    if matcher is not None:                          # continuous re-anchoring while walking: static structure, people masked
        try:
            dep_s = np.where(excl, np.nan, dep) if excl.any() else dep
            out["match"] = matcher.match(backproject(dep_s, K, frame["T_wc"], stride=3), frame["pose"][:2], sigma)
        except Exception as e:
            out["match"] = {"ok": False, "reason": f"{type(e).__name__}: {e}"[:160]}
    for d in dets:
        if _label(d) != "person" or float(d.score) < 0.5:
            continue
        m = np.asarray(d.mask, bool) & (dep > 0.2) & (dep < 8.0)
        if m.sum() < 80:
            continue
        zm = float(np.median(dep[m])); sel = m & (np.abs(dep - zm) < 0.35)
        pw = backproject(dep, K, frame["T_wc"], mask=sel)
        pw = pw[(pw[:, 2] > 0.05) & (pw[:, 2] < 2.2)]
        if len(pw) >= 50:
            x0, y0, x1, y1 = (int(v) for v in d.box_xyxy)
            H_, W_ = rgb.shape[:2]
            out["people"].append({"xy": [round(float(v), 3) for v in np.median(pw[:, :2], 0)], "range_m": round(zm, 2), "score": round(float(d.score), 2),
                                  # livePerception: depth height (posture while still) and a crop for the Cosmos validation (memory only)
                                  "z_top": round(float(np.percentile(pw[:, 2], 97)), 3), "clipped_top": bool(y0 <= 2),
                                  "_crop": np.ascontiguousarray(rgb[max(0, y0 - 20):min(H_, y1 + 20), max(0, x0 - 20):min(W_, x1 + 20)])})
    return out


def _no_crop(people):
    return [{k: v for k, v in p_.items() if k != "_crop"} for p_ in people or []]


def _scan_people(sc) -> List[Dict[str, Any]]:
    """A scan view's accepted persons in the camera-agent format (with the scan's Cosmos point confirmation and a crop)."""
    out, rgb = [], sc.get("rgb")
    for d in sc.get("dets", []) or []:
        if not (d.get("accepted") and d.get("xy")):
            continue
        p_ = {"xy": list(d["xy"]), "z_top": d.get("z_top"), "clipped_top": d.get("clipped_top"), "range_m": d.get("range_m"),
              "score": d.get("score"), "vlm_confirmed": d.get("vlm_confirmed"), "vlm_posture": d.get("vlm_posture"), "appearance": d.get("appearance")}
        if rgb is not None and d.get("crop"):
            x0, y0, x1, y1 = (int(v) for v in d["crop"]); p_["_crop"] = np.ascontiguousarray(rgb[y0:y1, x0:x1])
        out.append(p_)
    return out


def _live_job(perc, process, K, frame) -> Dict[str, Any]:
    """Camera agent frame (livePerception): SAM 3 person masks (lowest scheduler priority, latest frame wins) + aligned depth ->
    floor positions, depth height and crops. No map match (the safety checks do that)."""
    t0 = time.time()
    out = people_job(perc, process, K, frame, None, 0.3, blocking=False)
    out["camera_agent"] = True; out["worker_s"] = round(time.time() - t0, 3)
    return out


def _scan_watch_job(perc, process, K, frame) -> Dict[str, Any]:
    """people_job during a scan's scan_wait / describe_wait (perceptionGaps 2): non-blocking SAM 3, no map match."""
    t0 = time.time()
    out = people_job(perc, process, K, frame, None, 0.3, blocking=False)
    out["scan_watch"] = True; out["worker_s"] = round(time.time() - t0, 3)
    return out


def anchor_job(perc, process, K, frame, matcher, sigma) -> Dict[str, Any]:
    """Worker thread: one stationary head RGB-D frame -> SAM 3 person masks removed -> static-structure scan-to-map match."""
    import cv2
    pr = process(frame["raw"])
    rgb = pr["rgb"]; dep = pr["aligned_mm"].astype(np.float32) / 1000.0
    masked = 0
    try:
        for d in perc.segment(rgb, ["person"], kind="anchor"):
            if _label(d) == "person" and float(d.score) >= 0.35:
                mk = cv2.dilate(np.asarray(d.mask, bool).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
                dep[mk] = np.nan; masked += 1
    except Exception as e:
        return {"sim_t": frame["sim_t"], "match": {"ok": False, "reason": f"SAM 3 unavailable, no person masking: {e}"[:200]}}
    pts = backproject(dep, K, frame["T_wc"], stride=3)
    return {"sim_t": frame["sim_t"], "people_masked": masked, "match": matcher.match(pts, frame["pose"][:2], sigma)}


def _posture_said(text) -> Optional[str]:
    """'standing' / 'sitting' when a VLM description states exactly one of them, else None."""
    t_ = str(text or "").lower()
    st, si = bool(re.search(r"\bstand(s|ing)?\b", t_)), bool(re.search(r"\b(sit|sits|sitting|seated)\b", t_))
    return "standing" if st and not si else "sitting" if si and not st else None


def fuse(scans, prior: MapPrior, pos_std: Optional[float] = None, own_sigma: Optional[float] = None, sigma_limit: Optional[float] = None):
    """Persons across views (0.6 m), tables across views (0.8 m). Person table = nearest OBSERVED table within 1.3 m, else
    the nearest mapped seat's table (layout prior, labelled). pos_std: the person's position std (camera range + own pose
    sigma). A table is assigned only when it is unambiguous under that uncertainty: no other table's seat (layout prior) /
    centre (observed table id) lies within the nearest one's distance + 2 std (e2ediag_4 F4-4: a standing visitor 0.85 m
    from table_a's seat and 1.60 m from table_b's, std 0.87 m, became sitting_at(table_a)). With own sigma above the walk
    limit (or unknown) only a table identified in the current frame (SAM 3 + depth) is used, never the layout-prior seat
    table (coordinator F3a-4 / F4-4). Posture from depth height only
    when at least one view shows the person's top (a person cut off at the image top has no measured height: unknown)."""
    tabs = []
    for s in scans:
        for t in s.get("tables", []):
            if "xy" not in t:
                continue
            xy = np.array(t["xy"])
            c = next((c for c in tabs if np.linalg.norm(c["xy"] - xy) < 0.8), None)
            if c is None:
                tabs.append({"xy": xy.copy(), "w": t["n_points"], "views": 1, "z_top": t["z_top"], "mapped_id": t["mapped_id"]})
            else:
                w = c["w"] + t["n_points"]; c["xy"] = (c["xy"] * c["w"] + xy * t["n_points"]) / w; c["w"] = w; c["views"] += 1
    for c in tabs:
        tid, dist = prior.nearest_table(c["xy"])
        c["mapped_id"] = tid if dist < 1.0 else None; c["mapped_dist_m"] = round(dist, 3)
    merged = {}                                         # partial views of one mapped table are one table
    for c in tabs:
        k = c["mapped_id"] or id(c)
        if k in merged:
            m = merged[k]; w = m["w"] + c["w"]
            m["xy"] = (m["xy"] * m["w"] + c["xy"] * c["w"]) / w; m["w"] = w; m["views"] += c["views"]; m["z_top"] = max(m["z_top"], c["z_top"])
        else:
            merged[k] = dict(c)
    tabs = list(merged.values())
    for c in tabs:
        c["mapped_dist_m"] = round(prior.nearest_table(c["xy"])[1], 3)
    dets = [d for s in scans for d in s.get("dets", []) if d.get("accepted") and "xy" in d]
    t_of = {id(d): s.get("sim_t") for s in scans for d in s.get("dets", [])}     # simulation time of the frame each detection came from
    cl = []
    for d in sorted(dets, key=lambda d: -d["n_points"]):
        xy = np.array(d["xy"])
        c = next((c for c in cl if np.linalg.norm(c["xy"] - xy) < 0.6), None)
        if c is None:
            cl.append({"xy": xy.copy(), "w": d["n_points"], "views": [d], "z_top": d["z_top"], "z_med": d["z_med"]})
        else:
            w = c["w"] + d["n_points"]; c["xy"] = (c["xy"] * c["w"] + xy * d["n_points"]) / w; c["w"] = w
            c["views"].append(d); c["z_top"] = max(c["z_top"], d["z_top"])
    persons = []
    for c in cl:
        best = max(c["views"], key=lambda v: v["n_points"])
        table, tsrc, seat, sd = assign_table(c["xy"], prior, tabs, pos_std, own_sigma, sigma_limit)     # livePerception: one rule
        tops = [v["z_top"] for v in c["views"] if not v.get("clipped_top")]
        if best.get("vlm_posture"):
            posture, psrc = best.get("vlm_posture"), "VLM"
        elif tops:
            posture, psrc = ("sitting" if max(tops) < 1.45 else "standing"), "depth height (z_top < 1.45 m = sitting), views with the top in view"
        else:
            posture, psrc = "unknown", "person cut off at the top of every view: height not measured"
        persons.append({"position": _r([c["xy"][0], c["xy"][1], c["z_med"]]), "z_top": c["z_top"], "views": len(c["views"]),
                        "posture": posture, "posture_source": psrc,
                        "appearance": best.get("appearance"), "table": table, "table_source": tsrc,
                        "nearest_seat": seat["id"] if sd < 1.0 else None, "seat_dist_m": round(sd, 3),
                        "sam3_score": best["score"], "vlm_confirmed": best.get("vlm_confirmed"), "n_points": best["n_points"],
                        "range_m": best["range_m"],
                        # frame times (simulation s) of the views that saw this person: when the camera actually saw them
                        "t_sim_seen": max((float(t_of[id(v)]) for v in c["views"] if t_of.get(id(v)) is not None), default=None),
                        "t_sim_first": min((float(t_of[id(v)]) for v in c["views"] if t_of.get(id(v)) is not None), default=None),
                        "_best": best})
    tables = [{"id": t["mapped_id"], "position": _r([t["xy"][0], t["xy"][1], t["z_top"]]), "views": t["views"],
               "mapped_dist_m": t["mapped_dist_m"]} for t in tabs]
    return persons, tables


# ============================================================================================ live range guard
GO2_LIVE_CFG = {"front": 0.38, "back": 0.38, "half_w": 0.20, "z_lo": 0.06, "z_hi": 1.10, "body_pad": 0.04, "noise": 0.03,
                "stop_ahead": 0.30, "stop_ahead_final": 0.10, "slow_ahead": 0.55, "corridor_pad": 0.05, "stop_side": 0.05,
                "slow_side": 0.30, "stop_back": 0.15, "turn_pad": 0.03, "min_pts": 6,
                "foot_out": 0.12, "foot_z": 0.20}   # own swinging feet: up to 0.32 m beside the centre line, below 0.20 m   # turn_pad 0.03 (was 0.05): lighter Go2 rules, Dhruv 2026-11-28 15:58


def _box_dist(P_, F: float, B: float, W: float):
    """Distance of points (robot frame) to the footprint rectangle [-B, F] x [-W, W] (0 inside)."""
    ex = np.maximum(np.maximum(P_[:, 0] - F, -B - P_[:, 0]), 0.0)
    ey = np.maximum(np.abs(P_[:, 1]) - W, 0.0)
    return np.hypot(ex, ey)


def _opening(P_, vx: float, vy: float, wz: float, F: float, B: float, W: float, path_m: float = 0.25, eps: float = 0.005):
    """True for returns the commanded twist moves away from: their distance to the footprint never decreases over the next
    path_m of travel (checked every quarter; the rotation scales with the path) and has grown by more than eps at the end."""
    v = math.hypot(vx, vy)
    if v < 1e-6:
        return np.zeros(len(P_), bool)
    d0 = _box_dist(P_, F, B, W)
    ok = np.ones(len(P_), bool)
    for s in (0.25 * path_m, 0.5 * path_m, 0.75 * path_m, path_m):
        dx, dy, th = vx / v * s, vy / v * s, wz / v * s
        c_, s_ = math.cos(-th), math.sin(-th)
        Q = P_[:, :2] - np.array([dx, dy])
        Q = np.stack([c_ * Q[:, 0] - s_ * Q[:, 1], s_ * Q[:, 0] + c_ * Q[:, 1]], 1)
        d = _box_dist(Q, F, B, W)
        ok &= d >= d0 - 1e-9
        if s == path_m:
            ok &= d > d0 + eps
    return ok


def live_clearance(pts, vx: float, wz: float, final: bool = False, cfg: Optional[dict] = None, vy: float = 0.0) -> Dict[str, Any]:
    """Pose-independent clearance from this robot's own L1 lidar. pts: (N, 3) points of the last ~0.35 s in the gravity-levelled
    base frame (x forward, y left, z above the floor). Every return in the height band is treated as a possible person (lidar
    cannot tell people from furniture), so the PASSING clearance (0.3 m, Dhruv 2026-11-26 23:48) applies along the direction of
    travel: stop when the swept corridor ahead (behind when reversing) is closer than that to the footprint edge, slow to the
    passing speed when anything is within slow_ahead / slow_side, and refuse an in-place turn whose swept circle would touch a
    return. Returns {stop, slow, reason, ahead_m, behind_m, side_m, turn_m, n}."""
    c = dict(GO2_LIVE_CFG, **(cfg or {}))
    out = {"stop": False, "slow": False, "reason": None, "ahead_m": None, "behind_m": None, "side_m": None, "turn_m": None, "n": 0}
    if pts is None or len(pts) == 0:
        return out
    P_ = np.asarray(pts, float)
    P_ = P_[(P_[:, 2] > c["z_lo"]) & (P_[:, 2] < c["z_hi"])]
    F, B, W, pad = c["front"], c["back"], c["half_w"], c["body_pad"]
    own = _own_body_mask(P_, c)
    P_ = P_[~own]                                            # returns from the robot's own legs/body (incl. the swinging-feet band)
    out["n"] = int(len(P_))
    if not len(P_):
        return out
    k = int(c["min_pts"])

    def kth(d):                                              # robust minimum: the k-th smallest distance (noise rejection)
        d = np.sort(d)
        return float(d[min(k, len(d)) - 1]) if len(d) >= k else None
    cor = np.abs(P_[:, 1]) < W + c["corridor_pad"]
    ah = kth(P_[cor & (P_[:, 0] >= F), 0] - F)
    bh = kth(-B - P_[cor & (P_[:, 0] <= -B), 0])
    beside = (P_[:, 0] > -B) & (P_[:, 0] < F)
    sd = kth(np.abs(P_[beside, 1]) - W)
    # e2ediag_8 F8-4: the side stop (stop_side, unchanged) counts only returns the commanded motion does not move away from.
    # Before, any return within 0.05 m beside the footprint froze every forward/back motion, including the one that opens the
    # gap, so a Go2 that drifted to 0.046 m from a chair during an in-place turn could never leave (748 s to the end).
    sd_close = sd
    if sd is not None and sd < c["stop_side"] and abs(vx) > 0.02 and os.environ.get("CROSSBOT_GO2_SIDE_OPENING", "1") != "0":
        nb = beside & (np.abs(P_[:, 1]) - W < c["stop_side"])
        op = np.zeros(len(P_), bool)
        op[nb] = _opening(P_[nb], float(vx), float(vy), float(wz), F, B, W)
        sd_close = kth(np.abs(P_[beside & ~op, 1]) - W)
        out["side_opening_n"] = int(op.sum())
    R = math.hypot(max(F, B), W)
    tr = kth(np.hypot(P_[:, 0], P_[:, 1]) - R)
    out.update(ahead_m=None if ah is None else round(ah, 3), behind_m=None if bh is None else round(bh, 3),
               side_m=None if sd is None else round(sd, 3), turn_m=None if tr is None else round(tr, 3))
    stop_a = (c["stop_ahead_final"] if final else c["stop_ahead"]) + c["noise"]
    if vx > 0.02 and ah is not None and ah < stop_a:
        out.update(stop=True, reason=f"live lidar: return {ah:.2f} m ahead of the footprint (< {stop_a:.2f} m)")
    elif vx < -0.02 and bh is not None and bh < c["stop_back"] + c["noise"]:
        out.update(stop=True, reason=f"live lidar: return {bh:.2f} m behind the footprint while reversing")
    elif abs(vx) > 0.02 and sd_close is not None and sd_close < c["stop_side"]:
        out.update(stop=True, reason=f"live lidar: return {sd_close:.2f} m beside the footprint")
    elif abs(vx) <= 0.02 and abs(wz) > 0.05 and tr is not None and tr < c["turn_pad"]:
        out.update(stop=True, reason=f"live lidar: in-place turn would sweep within {tr:.2f} m of a return")
    if not out["stop"] and abs(vx) > 0.02 and ((ah is not None and ah < c["slow_ahead"]) or (sd is not None and sd < c["slow_side"] + c["noise"])):
        out["slow"] = True
    return out


def wide_match(mt, P, base_xy, win: float, step: float = 0.06, yaw_deg: float = 6.0, yaw_step: float = 2.0, n_max: int = 900) -> Dict[str, Any]:
    """Recovery scan match over a WIDE window (3 sigma, up to 3.5 m; the walking matcher stops at 0.9 m): coarse grid of the matcher's own
    distance field over +-win and +-yaw_deg, then the matcher's normal acceptance tests around the best offset. Refused when a
    second, distinct optimum (> 0.5 m away) scores almost as well (ambiguity ratio >= 0.8)."""
    p = np.asarray(P, float)
    p = p[np.isfinite(p).all(1) & (p[:, 2] > mt.zb[0]) & (p[:, 2] < mt.zb[1])]
    if mt.seats and len(p):
        S_ = np.asarray(mt.seats)
        p = p[np.min(np.linalg.norm(p[:, None, :2] - S_[None, :, :], axis=2), axis=1) > mt.seat_excl + 0.05]
    if len(p) < mt.min_inliers:
        return {"ok": False, "reason": f"only {len(p)} static-candidate points", "window_m": round(win, 2)}
    if len(p) > n_max:
        p = p[np.random.default_rng(1).choice(len(p), n_max, replace=False)]
    b = np.asarray(base_xy[:2], float); rel = p[:, :2] - b
    g = np.arange(-win, win + 1e-9, step); gx, gy = np.meshgrid(g, g); offs = np.stack([gx.ravel(), gy.ravel()], 1)
    smin = np.full(len(offs), np.inf)
    for dyaw in np.radians(np.arange(-yaw_deg, yaw_deg + 1e-9, yaw_step)):
        c_, s_ = math.cos(dyaw), math.sin(dyaw)
        rr = rel @ np.array([[c_, s_], [-s_, c_]])
        for k in range(0, len(offs), 1500):
            o_ = offs[k:k + 1500]
            sc = mt._d(b[None, None, :] + o_[:, None, :] + rr[None, :, :]).mean(axis=1)
            smin[k:k + 1500] = np.minimum(smin[k:k + 1500], sc)
    i = int(np.argmin(smin)); off = offs[i]; best = float(smin[i])
    far = np.linalg.norm(offs - off[None, :], axis=1) > 0.5
    second = float(smin[far].min()) if far.any() else float("inf")
    ratio = best / second if second > 0 else 1.0
    Pq = np.asarray(P, float).copy(); Pq[:, :2] += off              # points as they would be with the coarse correction applied
    ref = mt.match(Pq, (b + off).tolist(), 0.12)
    ok = bool(ref.get("ok")) and ratio < 0.8
    reason = None if ok else (ref.get("reason") or f"ambiguous: second optimum scores {ratio:.2f} of the best")
    return {"ok": ok, "reason": reason, "dx": round(float(off[0] + (ref.get("dx") or 0.0)), 3), "dy": round(float(off[1] + (ref.get("dy") or 0.0)), 3),
            "sigma_xy_m": ref.get("sigma_xy_m"), "ambiguity": round(ratio, 3), "coarse_score": round(best, 4), "window_m": round(win, 2),
            "refine": {k: ref.get(k) for k in ("ok", "reason", "inliers", "inlier_frac", "resid_m")}, "n": int(len(p))}



SENSOR_ENVELOPE = {"disk_m": 0.5, "pass_m": 0.3, "people_m": 0.5, "person_r": 0.25, "step_m": 0.05, "max_advance_m": 2.0,
                   "max_range_m": 4.0, "sector_deg": 30.0, "sigma_k": 1.0}   # pack safety.yaml values (disk, passing, people, sigma_k)


def _own_body_mask(P_, c):
    F, B, W, pad = c["front"], c["back"], c["half_w"], c["body_pad"]
    body = (P_[:, 0] > -B - pad) & (P_[:, 0] < F + pad) & (np.abs(P_[:, 1]) < W + pad) & (P_[:, 2] < 0.60)
    # r4: an in-place turn was admitted (nearest return > 0.46 m) and 0.35 s later a return 0.31 m from the centre stopped it; distances
    # from the centre do not change when turning in place, so that return was most likely the robot's own swinging feet. Feet band:
    # below foot_z, up to foot_out beyond the body side.
    feet = (P_[:, 0] > -B - pad) & (P_[:, 0] < F + pad) & (np.abs(P_[:, 1]) < W + c.get("foot_out", 0.12)) & (P_[:, 2] < c.get("foot_z", 0.20))
    return body | feet


def corridor_admission(pts, bearing_deg: float, distance_m: float, people=(), cfg: Optional[dict] = None,
                       env: Optional[dict] = None, sigma_m: float = 0.0) -> Dict[str, Any]:
    """advance admission from LIVE range data only, in the robot's own gravity-levelled base frame (x forward, y left, z up;
    no map, no global pose). pts: (N, 3) returns (L1 lidar and/or head depth); people: [(x, y, std)] perceived people in the
    same frame. The robot would turn to bearing_deg and walk straight. Returns the largest admitted distance s <= distance_m
    such that, for every s' <= s:
      * passing: no return within pass_m + noise of the footprint edge in the space the body newly sweeps on the way to s'
        (x in (front, s' + front + pass_m + noise], |y| < half_w + pass_m + noise);
      * stop/turn disk: no return within max(disk_m, body radius + turn_pad) + noise of the robot centre at s';
      * people: no perceived person (radius person_r, + its std) within people_m of the swept footprint or of the footprint at s'.
    Every return in the height band counts (lidar cannot tell people from furniture). All three margins are widened by
    sigma_k x sigma_m only for perceived people (capped at 0.3 m); live returns use the lidar noise (lighter Go2 rules, Dhruv 15:58).
    {admitted_m, requested_m, limit, ...}."""
    c = dict(GO2_LIVE_CFG, **(cfg or {}))
    e = dict(SENSOR_ENVELOPE, **(env or {}))
    req = float(min(max(0.0, float(distance_m)), e["max_advance_m"]))
    b = math.radians(float(bearing_deg))
    # lighter Go2 rules (Dhruv 2026-11-28 15:58): live returns are measured from the robot itself, so their passing margin and
    # stop disk use the lidar noise only (no map-pose sigma; disk = swept body + turn_pad + noise); perceived people keep
    # sigma_k x own sigma, capped at 0.3 m
    sk = min(0.3, float(e.get("sigma_k", 1.0)) * max(0.0, float(sigma_m or 0.0)))
    F, B, W = c["front"], c["back"], c["half_w"]
    u = c["noise"]
    R_body = math.hypot(max(F, B), W)
    disk = R_body + c["turn_pad"] + u
    P_ = np.zeros((0, 3)) if pts is None or len(pts) == 0 else np.asarray(pts, float).reshape(-1, 3)
    P_ = P_[(P_[:, 2] > c["z_lo"]) & (P_[:, 2] < c["z_hi"])]
    P_ = P_[~_own_body_mask(P_, c)] if len(P_) else P_
    cb, sb = math.cos(b), math.sin(b)
    X = P_[:, 0] * cb + P_[:, 1] * sb if len(P_) else np.zeros(0)
    Y = -P_[:, 0] * sb + P_[:, 1] * cb if len(P_) else np.zeros(0)
    k = int(c["min_pts"])
    lat = W + e["pass_m"] + u
    side = np.abs(Y) < lat
    ppl = []
    for q in people or []:
        qx, qy = float(q[0]) * cb + float(q[1]) * sb, -float(q[0]) * sb + float(q[1]) * cb
        ppl.append((qx, qy, float(q[2]) if len(q) > 2 else 0.25))
    out = {"requested_m": round(req, 3), "bearing_deg": round(float(bearing_deg), 1), "n_points": int(len(P_)), "people": len(ppl),
           "sigma_margin_m": round(sk, 3),
           "disk_m": round(disk, 3), "passing_m": round(e["pass_m"] + u, 3), "people_m": e["people_m"]}
    admitted, limit = 0.0, None
    s = 0.0
    while s <= req + 1e-9:
        # newly swept space only: returns already beside the body where it stands (x in [-back, front]) keep their lateral
        # distance on a straight walk, so they never block leaving (e2ediag_3a: the Go2 stood 0.27 m from a chair edge);
        # they still count for the stop disk below
        sweep = side & (X > F) & (X < s + F + e["pass_m"] + u)
        n_sweep = int(sweep.sum())
        d_disk = np.hypot(X - s, Y) if len(X) else np.zeros(0)
        n_disk = int((d_disk < disk).sum())
        why = None
        if n_sweep >= k:
            why = f"return {float(np.sort(np.abs(Y[sweep]) - W)[min(k, n_sweep) - 1]):.2f} m beside / {float(np.sort(X[sweep] - s - F)[min(k, n_sweep) - 1]):.2f} m ahead of the swept footprint (passing {e['pass_m'] + u:.2f} m)"
        elif n_disk >= k:
            why = f"return {float(np.sort(d_disk)[min(k, n_disk) - 1]):.2f} m from the centre at {s:.2f} m (disk {disk:.2f} m)"
        else:
            for (qx, qy, qs) in ppl:
                r = e["people_m"] + e["person_r"] + qs + sk
                in_sweep = abs(qy) < W + r and -B - r < qx < s + F + r
                if in_sweep:
                    why = f"perceived person at ({qx:.2f}, {qy:.2f}) m within {e['people_m']:.2f} m (+ {qs:.2f} m std) of the swept footprint"
                    break
        if why:
            limit = why
            break
        admitted = s
        s = round(s + e["step_m"], 4)
    if limit is None and admitted < req - 1e-9:
        limit = "requested distance"
    ahead = X[side & (X > F)] - F if len(X) else np.zeros(0)
    besides = np.abs(Y[(X > -B) & (X < admitted + F)]) - W if len(X) else np.zeros(0)
    out.update(admitted_m=round(admitted, 3), limit=limit or "none (requested distance admitted)",
               nearest_ahead_m=round(float(np.sort(ahead)[min(k, len(ahead)) - 1]), 3) if len(ahead) >= k else None,
               nearest_beside_m=round(float(np.sort(besides[besides > -W])[min(k, int((besides > -W).sum())) - 1]), 3) if int((besides > -W).sum()) >= k else None)
    return out


def free_space_sectors(pts, people=(), pose_world=None, prior=None, cfg: Optional[dict] = None, env: Optional[dict] = None,
                       sigma_m: float = 0.0) -> List[Dict[str, Any]]:
    """Per sector (sector_deg wide, robot frame, 0 = straight ahead, counter-clockwise positive) from LIVE range points in the
    base frame: nearest_m (k-th nearest return in the sector, from the robot centre, up to max_range_m), advance_m (what
    corridor_admission would admit along the sector centre, <= max_advance_m) and what bounds it: person (a perceived person
    within 0.5 m of the nearest return), and with the robot's own pose estimate and the layout prior only as a LABEL:
    wall (mapped static structure), furniture (within 0.7 m of a mapped table or seat), unmapped obstacle, or unknown (no
    return within max_range_m). Labels never change the distances."""
    c = dict(GO2_LIVE_CFG, **(cfg or {}))
    e = dict(SENSOR_ENVELOPE, **(env or {}))
    P_ = np.zeros((0, 3)) if pts is None or len(pts) == 0 else np.asarray(pts, float).reshape(-1, 3)
    P_ = P_[(P_[:, 2] > c["z_lo"]) & (P_[:, 2] < c["z_hi"])]
    P_ = P_[~_own_body_mask(P_, c)] if len(P_) else P_
    ang = np.degrees(np.arctan2(P_[:, 1], P_[:, 0])) if len(P_) else np.zeros(0)
    rng_ = np.hypot(P_[:, 0], P_[:, 1]) if len(P_) else np.zeros(0)
    k = int(c["min_pts"]); n = int(round(360.0 / e["sector_deg"]))
    out = []
    for i in range(n):
        ctr = _wrap(math.radians(i * e["sector_deg"]))
        dlt = (ang - math.degrees(ctr) + 180.0) % 360.0 - 180.0
        sel = (np.abs(dlt) <= e["sector_deg"] / 2.0) & (rng_ <= e["max_range_m"])
        row = {"bearing_deg": round(math.degrees(ctr), 1), "nearest_m": None, "bound": "unknown (no return within %.1f m)" % e["max_range_m"]}
        if int(sel.sum()) >= k:
            order = np.argsort(rng_[sel]); j = order[min(k, len(order)) - 1]
            q = P_[sel][j]; row["nearest_m"] = round(float(rng_[sel][j]), 2)
            near_p = [p for p in (people or []) if math.hypot(float(p[0]) - q[0], float(p[1]) - q[1]) < 0.5]
            if near_p:
                row["bound"] = "person (perceived)"
            elif pose_world is not None and prior is not None:
                cy, sy = math.cos(pose_world[2]), math.sin(pose_world[2])
                wx, wy = pose_world[0] + cy * q[0] - sy * q[1], pose_world[1] + sy * q[0] + cy * q[1]
                try:
                    _, dt_ = prior.nearest_table((wx, wy))
                except Exception:
                    dt_ = 9.0
                try:
                    _, ds_ = prior.nearest_seat((wx, wy))
                except Exception:
                    ds_ = 9.0
                r_, c_ = prior.rc(wx, wy)
                win = prior.free[max(0, r_ - 2):r_ + 3, max(0, c_ - 2):c_ + 3] if prior.inb(r_, c_) else None
                mapped = win is not None and win.size > 0 and not bool(win.all())
                row["bound"] = ("furniture (layout-prior label)" if min(dt_, ds_) < 0.7 else
                                "wall / fixed structure (layout-prior label)" if mapped else "unmapped obstacle")
            else:
                row["bound"] = "obstacle"
        row["advance_m"] = corridor_admission(P_, row["bearing_deg"], e["max_advance_m"], people, cfg, env, sigma_m)["admitted_m"]
        out.append(row)
    return out


def to_base(P_world, pose):
    """World points -> the robot's gravity-levelled base frame through its own pose estimate (x, y, yaw)."""
    P_ = np.asarray(P_world, float).reshape(-1, 3)
    cy, sy = math.cos(pose[2]), math.sin(pose[2])
    dx, dy = P_[:, 0] - pose[0], P_[:, 1] - pose[1]
    return np.stack([cy * dx + sy * dy, -sy * dx + cy * dy, P_[:, 2]], 1)


class _Recover:
    """Sensor-only recovery when the robot's own sigma stays above the walk limit after the stationary fixes (e2ediag_1: the Go2
    sat at sigma 0.67-0.81 m and the team retried surveys 50 times). Sequence, each step only from its own sensors:
      1. stand still recover_still_s, several full L1 revolutions -> wide-window match (wide_match);
      2. turn about 90 deg in place (only when turn_admission holds: 0.50 m disk + noise clear of live returns, + own sigma for remembered people, and
         perceived people, re-checked every tick) and match again;
      3. retrace its own breadcrumb trail (odometry-relative, no global pose) back to where its sigma was <= 0.45 m, at most
         recover_retrace_m at <= recover_speed with the live range guard, then match again;
      4. otherwise fail: the caller stops in place and reports."""
    PLAN = ("still", "turn", "still", "sweep", "still")
    # (retrace removed 2026-11-28: it walked up to recover_retrace_m above the sigma gate; e2ediag_3a seq 0004/0005 walked
    # 1.7-1.9 m that way. Dhruv 00:00: above the gate only stationary recovery with clearance-checked turns.)
    # sweep (e2ediag_3a): the L1 wide matches near the entrance were rejected at inlier fraction 0.24-0.39 although the last one
    # agreed with the true error (diagnosis record fullCafeTrial/e2eDiag3/liveFindings2352); the head camera sees walls and
    # counters only in some directions, so it scans up to 4 headings 90 deg apart, standing still at each, and matches the
    # static structure in the head depth with the walking matcher and its unchanged acceptance thresholds.

    def __init__(self, ctl, why: str):
        self.c, self.why = ctl, why
        self.k, self.stage, self.t_stage, self.fut = 0, self.PLAN[0], None, None
        self.log: List[dict] = []
        self.path, self.turn_to, self.blocked_t = None, None, None
        self.sw = None

    def _advance(self, t, note=None):
        if note:
            self.log.append({"t": round(t, 2), "stage": self.stage, "note": note})
        self.k += 1; self.t_stage = t; self.c._recovery_motion = False
        if self.k >= len(self.PLAN):
            return "fail", f"recovery failed after {len(self.log)} attempts: " + "; ".join(str(x.get("note") or x.get("result")) for x in self.log[-3:])
        self.stage = self.PLAN[self.k]
        return "run", (0.0, 0.0, 0.0)

    def step(self, t, pose):
        c = self.c
        if self.t_stage is None:
            self.t_stage = t
        p, yaw = pose[:2], pose[2]
        if self.stage == "still":
            c._recovery_motion = False
            if t - self.t_stage < c.recover_still_s:
                return "run", (0.0, 0.0, 0.0)
            sel = [x[2] for x in c.lidar_buf if x[0] >= self.t_stage + 0.3]
            mt = getattr(c, "_lidar_matcher", None)
            P_ = np.concatenate(sel, 0) if sel else None
            if P_ is None or mt is None or len(P_) < 200:
                return self._advance(t, "too few lidar points while still")
            for q in c.people_xy():
                P_ = P_[np.linalg.norm(P_[:, :2] - np.asarray(q[:2], float)[None, :], axis=1) > 0.45]
            o = c.body.odom; base = [o.x, o.y]; win = float(min(c.recover_win_max_m, max(0.9, c.recover_win_k * c.own_sigma())))
            self.fut = c.lidar_pool.submit(wide_match, mt, P_, base, win); self.stage_match_t = time.time()
            self.stage = "match"
            return "run", (0.0, 0.0, 0.0)
        if self.stage == "match":
            if not self.fut.done():
                if time.time() - self.stage_match_t > 30.0:
                    self.stage = self.PLAN[self.k]; return self._advance(t, "wide match took > 30 s")
                return "run", (0.0, 0.0, 0.0)
            try:
                m = self.fut.result()
            except Exception as e:
                m = {"ok": False, "reason": f"{type(e).__name__}: {e}"[:160]}
            self.log.append({"t": round(t, 2), "stage": "match", "result": m.get("reason") or "accepted", **{k: m.get(k) for k in ("dx", "dy", "ambiguity", "window_m", "sigma_xy_m")}})
            c.event("recovery_match", **{k: v for k, v in m.items() if k != "refine"}, refine=m.get("refine"))
            if m.get("ok"):
                o = c.body.odom
                o.x += m["dx"]; o.y += m["dy"]
                c._s0 = max(float(m.get("sigma_xy_m") or 0.2), c.lidar_sigma_floor.get("lidar_still", 0.2))
                c._ver = c._unver = c._slow = c._slip = 0.0; o.ext_var = c._s0 ** 2
                c.last_still_fix_t = c.last_anchor_t = t
                c.counts["recovery_fixes"] = c.counts.get("recovery_fixes", 0) + 1
                return "done", m
            self.stage = self.PLAN[self.k]
            return self._advance(t)
        if self.stage == "sweep":
            return self._sweep(t, p, yaw)
        if self.stage == "turn":
            ta = c.turn_admission()                       # before the turn and on every tick while turning
            if not ta["ok"]:
                c.event("turn_refused", where="recovery_turn", **ta)
                self.turn_to = None
                return self._advance(t, "turn " + ("skipped" if self.turn_to is None else "stopped") + ": " + str(ta["reason"]))
            if self.turn_to is None:
                self.turn_to = _wrap(yaw + math.pi / 2)
            e = _wrap(self.turn_to - yaw)
            if abs(e) < 0.1 or t - self.t_stage > 8.0:
                self.turn_to = None
                return self._advance(t, f"turned (residual {math.degrees(e):.0f} deg)")
            return "run", (0.0, 0.0, math.copysign(max(0.4, min(0.8, 1.5 * abs(e))), e))
        if self.stage == "retrace":
            if self.path is None:
                if c.people_down_for(t) is not None or getattr(c.body, "lidar", None) is None:
                    return self._advance(t, "retrace skipped: people perception or live lidar unavailable")
                pts, d, last = [], 0.0, (float(p[0]), float(p[1]))
                for (x, y, s, _) in reversed(c.trail[:-1]):
                    d += math.hypot(x - last[0], y - last[1]); last = (x, y); pts.append(np.array([x, y]))
                    if s <= 0.45 or d >= c.recover_retrace_m:
                        break
                if d < 0.3:
                    return self._advance(t, f"retrace skipped: own trail only {d:.2f} m")
                self.path = pts; self.log.append({"t": round(t, 2), "stage": "retrace", "note": f"retracing {d:.2f} m of its own trail"})
                c.event("recovery_retrace", length_m=round(d, 2), waypoints=len(pts))
            if not self.path or t - self.t_stage > 60.0:
                return self._advance(t, "retrace done" if not self.path else "retrace budget 60 sim s used")
            w = self.path[0]; dv = w - p; dist = float(np.linalg.norm(dv))
            if dist < 0.12:
                self.path.pop(0); return "run", (0.0, 0.0, 0.0)
            e = _wrap(math.atan2(dv[1], dv[0]) - yaw)
            c._recovery_motion = True
            cmd = (0.0, 0.0, math.copysign(max(0.35, min(0.7, 1.2 * abs(e))), e)) if abs(e) > 0.5 else (c.recover_speed, 0.0, float(np.clip(1.5 * e, -0.5, 0.5)))
            lc = c.live_check(cmd[0], cmd[2])
            if lc is not None and lc.get("stop"):
                self.blocked_t = self.blocked_t or t
                if t - self.blocked_t > 6.0:
                    self.path = []; return self._advance(t, "retrace blocked by a live lidar return for 6 s")
                return "run", (0.0, 0.0, 0.0)
            self.blocked_t = None
            return "run", cmd
        return self._advance(t, f"unknown stage {self.stage}")

    def _sweep(self, t, p, yaw):
        c = self.c
        c._recovery_motion = False
        if self.sw is None:
            if getattr(c.body, "odom", None) is None or not callable(getattr(c, "capture", None)):
                return self._advance(t, "sweep skipped: no odometry or head camera")
            if getattr(c, "_matcher", None) is None:
                from crossbot.sensors.static_map_match import StaticMapMatcher
                c._matcher = StaticMapMatcher(REPO / "envs" / "coffee_lab" / "maps" / "coffee_lab.yaml")
            self.sw = {"n": 0, "turn_to": None, "fut": None, "settle_t": t, "res": []}
        sw = self.sw
        if sw["turn_to"] is not None:                    # turning to the next heading (admission checked before and every tick)
            ta = c.turn_admission()
            if not ta["ok"]:
                c.event("turn_refused", where="recovery_sweep", **ta)
                sw["turn_to"] = None
                return self._advance(t, f"sweep turn stopped after {sw['n']} headings: {ta['reason']}")
            e = _wrap(sw["turn_to"] - yaw)
            if abs(e) < 0.1 or t - sw["turn_t"] > 8.0:
                sw["turn_to"], sw["settle_t"] = None, t
                return "run", (0.0, 0.0, 0.0)
            c._recovery_motion = True
            return "run", (0.0, 0.0, math.copysign(max(0.4, min(0.8, 1.5 * abs(e))), e))
        if sw["fut"] is None:
            if t - sw["settle_t"] < 0.6:                 # stand still before the frame (no motion blur, no latency error)
                return "run", (0.0, 0.0, 0.0)
            fr = c.capture()
            if fr is None:
                return "run", (0.0, 0.0, 0.0)
            sw["fut"] = c.lidar_pool.submit(still_depth_match, c.body.process, c.body.K, fr, c._matcher, max(0.3, c.own_sigma()), list(c.people_xy()))
            sw["fut_t"] = time.time()
            return "run", (0.0, 0.0, 0.0)
        if not sw["fut"].done():
            if time.time() - sw["fut_t"] > 30.0:
                sw["fut"] = None; sw["res"].append("match took > 30 s")
                return self._next_heading(t, p, yaw)
            return "run", (0.0, 0.0, 0.0)
        try:
            m = sw["fut"].result()
        except Exception as e:
            m = {"ok": False, "reason": f"{type(e).__name__}: {e}"[:160]}
        sw["fut"] = None
        self.log.append({"t": round(t, 2), "stage": "sweep", "heading_deg": m.get("heading_deg"), "result": m.get("reason") or "accepted",
                         **{k: m.get(k) for k in ("dx", "dy", "inlier_frac", "sigma_xy_m")}})
        c.event("recovery_sweep_match", **{k: v for k, v in m.items() if k != "refine"})
        if m.get("ok"):
            o = c.body.odom
            o.x += m["dx"]; o.y += m["dy"]
            c._s0 = max(float(m.get("sigma_xy_m") or 0.15), c.lidar_sigma_floor.get("head_depth", 0.15))
            c._ver = c._unver = c._slow = c._slip = 0.0; o.ext_var = c._s0 ** 2
            c.last_still_fix_t = c.last_anchor_t = t
            c.counts["recovery_fixes"] = c.counts.get("recovery_fixes", 0) + 1
            c.counts["recovery_sweep_fixes"] = c.counts.get("recovery_sweep_fixes", 0) + 1
            return "done", m
        sw["res"].append(str(m.get("reason"))[:60])
        return self._next_heading(t, p, yaw)

    def _next_heading(self, t, p, yaw):
        sw, c = self.sw, self.c
        sw["n"] += 1
        if sw["n"] >= 4:
            return self._advance(t, f"sweep: no head-depth match at {sw['n']} headings ({'; '.join(sw['res'][-4:])})")
        ta = c.turn_admission()
        if not ta["ok"]:
            c.event("turn_refused", where="recovery_sweep", **ta)
            return self._advance(t, f"sweep stopped after {sw['n']} headings (stationary scans only): {ta['reason']}")
        sw["turn_to"], sw["turn_t"] = _wrap(yaw + math.pi / 2), t
        return "run", (0.0, 0.0, 0.0)


def still_depth_match(process, K, frame, matcher, sigma, people_xy=()) -> Dict[str, Any]:
    """Worker thread: one head RGB-D frame taken standing still -> static-structure match (walls, counters) with the walking
    matcher; points within 0.6 m of a perceived person are dropped. Returns the matcher's result plus the heading."""
    pr = process(frame["raw"])
    dep = pr["aligned_mm"].astype(np.float32) / 1000.0
    pts = backproject(dep, K, frame["T_wc"], stride=3)
    for q in people_xy or []:
        pts = pts[np.linalg.norm(pts[:, :2] - np.asarray(q[:2], float)[None, :], axis=1) > 0.6]
    m = dict(matcher.match(pts, frame["pose"][:2], sigma) or {})
    m["heading_deg"] = round(math.degrees(float(frame["pose"][2])), 1)
    return m


def zero_rule_items(kwargs: dict) -> List[Dict[str, Any]]:
    """Zero-rule items of the Go2 cafe controller for the given binding kwargs (contract: crossbot.agents.team.core.zero_rule).
    Must stay importable without Isaac."""
    k = dict(kwargs or {})
    odo, obs, lidar = k.get("odometry", "sim"), k.get("policy_obs", "sim"), bool(k.get("lidar"))
    vlm_req = bool(k.get("require_vlm"))
    return [
        {"id": "F7", "name": "go2_pose_from_simulator", "active": odo != "leg", "kind": "sim_read",
         "detail": f"odometry={odo!r} ('leg' = joint encoders + IMU + L1/head-depth re-anchoring; 'sim' = simulator base pose)"},
        {"id": "GO2-OBS", "name": "go2_policy_obs_from_simulator", "active": obs != "imu", "kind": "sim_read",
         "detail": f"policy_obs={obs!r} ('imu' = IMU attitude and rates into the locomotion policy)"},
        {"id": "GO2-LIDAR", "name": "go2_without_live_range_guard", "active": not lidar, "kind": "rule",
         "detail": "lidar on: live range guard while walking and L1 re-anchoring" if lidar else "lidar off: no live range guard"},
        {"id": "GO2-VLM", "name": "go2_people_without_vlm_confirmation", "active": not vlm_req, "kind": "rule",
         "detail": "SAM 3 person masks must be confirmed by the VLM" if vlm_req else "require_vlm=false: unconfirmed SAM 3 masks register people"},
        {"id": "L-DOCK", "name": "go2_odometry_start_pose", "active": False, "kind": "prior",
         "detail": "odometry starts at the mapped go2_dock pose (labelled prior, then own sensors only); listed, not a rule"},
        {"id": "L1", "name": "go2_layout_prior", "active": False, "kind": "prior",
         "detail": "authored navigation map, region boxes and seat/table ids used for paths, view targets and names (labelled prior, "
                   "not counted as explored); listed, not a rule"},
    ]


# ============================================================================================ tasks (non-blocking)
class _Nav:
    """Pure pursuit along A* waypoints with the head-depth forward guard and stuck recovery (ported from the executor)."""

    def __init__(self, ctl, goal_xy, goal_yaw_deg=None, budget_s=70.0):
        self.c, self.goal, self.yaw = ctl, np.asarray(goal_xy, float), goal_yaw_deg
        self.budget, self.t0, self.wps, self.stage = budget_s, None, None, "plan"
        self.best = (1e9, 9.0, 0.0); self.backups = 0; self.guard_t0 = None; self.backup_t0 = None; self.turn_t0 = None
        self.legs = []
        self.fatal = False            # True: stopped for safety (localisation or people perception); callers must not walk on

    def _safety_gate(self, t, p):
        """In-walk safety, checked on every control tick (not only before the walk; go2team_1 walked on with sigma 3.5 m):
        1) own sigma above sigma_walk_limit: stop, stationary L1 fix (up to sigma_fix_max), then fail and report (wait-and-report
           rule of clearanceDecision / lidarFirst);
        2) people perception (SAM 3) failing for longer than people_down_max_s: person disks cannot be kept, stop and report."""
        c = self.c
        if self.stage in ("anchor", "anchor_turn", "recover"):
            return None
        if getattr(c.body, "odom", None) is None:            # no odometry sigma: fail-closed (F7 simulator pose is not used here)
            self.fatal = True
            c.event("walk_gate_stop", xy=_r(p), reason=c.walk_gate())
            return "fail", f"walk gate: {c.walk_gate()}; stopped in place and reporting"
        if getattr(c.body, "odom", None) is not None:
            s_ = c.own_sigma_checked()
            s = float("inf") if s_ is None else s_            # unknown / non-finite sigma counts as above the gate (fail-closed)
            if s > c.sigma_walk_limit:
                n = getattr(self, "sigma_fixes", 0)
                if n >= c.sigma_fix_max and not getattr(self, "recovered_once", False):
                    self.recovered_once = True                # sensor-only recovery before giving up (e2ediag_1 deadlock)
                    self.rec = _Recover(c, f"sigma {s:.2f} m > walk limit after {n} stationary fixes")
                    self.stage = "recover"
                    c.event("recovery_start", xy=_r(p), sigma=round(s, 3), fixes=n)
                    return "run", (0.0, 0.0, 0.0)
                if n >= c.sigma_fix_max:
                    self.fatal = True
                    c.counts["sigma_limit_stops"] = c.counts.get("sigma_limit_stops", 0) + 1
                    c.event("sigma_limit_stop", xy=_r(p), sigma=round(s, 3), fixes=n)
                    return "fail", (f"localisation cannot establish a safe route: own sigma {s:.2f} m > walk limit {c.sigma_walk_limit:.2f} m "
                                    f"after {n} stationary L1 fixes; stopped in place, waiting and reporting")
                self.sigma_fixes = n + 1
                c.event("sigma_limit_hold", xy=_r(p), sigma=round(s, 3), fix=self.sigma_fixes)
                c.anchor_request(f"sigma {s:.2f} m > walk limit {c.sigma_walk_limit:.2f} m: stationary fix {self.sigma_fixes}")
                c.last_anchor_t = t
                self.stage, self.after_anchor, self.anchor_t0 = "anchor", "plan", t
                return "run", (0.0, 0.0, 0.0)
            self.sigma_fixes = 0
        down = c.people_down_for(t)
        if down is not None and down > c.people_down_max_s:
            self.fatal = True
            c.event("people_perception_stop", xy=_r(p), down_s=round(down, 1))
            return "fail", f"people perception (SAM 3) unavailable for {down:.0f} s: person clearances cannot be kept; stopped in place and reporting"
        return None

    def _turn_room(self, t, p, ta):
        """The next waypoint needs an in-place turn, but a live lidar return is inside the turning disk (0.50 m + noise; robot-relative,
        no map sigma): turning here is not allowed (e2ediag_4: the Go2 at its wall dock could never turn, so every survey view timed
        out). Step WITHOUT rotating (0.15 m/s, forward/back/sideways) directly away from the nearest live return until the turn
        is admitted: at most turn_room_max_m per leg and 3 legs, each leg re-aimed away from the then-nearest return. The step
        is stopped by any live return in its own path (body box + 0.15 m) and by every walking check in drive() (walk gate,
        range guard, person clearances). No room: fail and report; never turn inside the disk."""
        c = self.c
        rm = getattr(self, "room", None)
        if rm is None or rm.get("u") is None:
            u = c.room_direction()
            legs = (rm or {}).get("legs", 0)
            if u is None or legs >= 3:
                moved = (rm or {}).get("total", 0.0)
                self.room = None
                c.event("turn_room_fail", xy=_r(p), reason=ta.get("reason"), legs=legs, moved_m=round(moved, 2))
                return "fail", (f"no room to turn in place: {ta.get('reason')}; stepped {moved:.2f} m away from the nearest returns "
                                f"({legs} legs) without clearing the turning disk; stopped and reporting")
            mode = "away"
            # e2ediag_8 F8-4: inside the seat/person envelope sideways steps are refused (F5b-3 option B), so a diagonal 'away'
            # step never moved. Use its straight forward/back part when that part is clear and opens the gap to the nearest return.
            se = c.seat_envelope()
            if se is not None and se.get("active") and abs(float(u[0])) >= 0.3:
                us = np.array([math.copysign(1.0, float(u[0])), 0.0])
                lc_s = c.live_check(0.15 * us[0], 0.0)
                if c.room_move_clear(us) and not (lc_s and lc_s.get("stop")):
                    u, mode = us, "straight (seat envelope: no sideways steps)"
            self.room = rm = {"t0": t, "p0": np.asarray(p, float).copy(), "u": u, "legs": legs + 1, "total": (rm or {}).get("total", 0.0)}
            c.event("turn_room_step", xy=_r(p), reason=ta.get("reason"), dir_robot=_r(u, 2), leg=rm["legs"], mode=mode)
        moved = float(np.linalg.norm(np.asarray(p, float) - rm["p0"]))
        if moved >= c.turn_room_max_m or not c.room_move_clear(rm["u"]) or t - rm["t0"] > 10.0:
            rm["total"] += moved; rm["u"] = None                       # next leg: re-aim away from the then-nearest return
            return "run", (0.0, 0.0, 0.0)
        self.best = (self.best[0], self.best[1], t)                     # making room is progress for the stuck detector
        c._slow_phase = True
        return "run", (0.15 * float(rm["u"][0]), 0.15 * float(rm["u"][1]), 0.0)

    def step(self, t, pose):
        """-> ('run', cmd) | ('done', None) | ('fail', reason)."""
        c = self.c
        if self.t0 is None:
            self.t0 = t
        if t - self.t0 > self.budget:
            return "fail", f"goal {_r(self.goal, 2)} not reached in {self.budget:.0f} sim s"
        p, yaw = pose[:2], pose[2]
        if self.stage == "recover":
            st_, out_ = self.rec.step(t, pose)
            if st_ == "run":
                return st_, out_
            c._recovery_motion = False
            self.rec_log = list(self.rec.log)
            if st_ == "done":
                c.event("recovery_done", xy=_r(p), sigma=round(c.own_sigma(), 3), log=self.rec_log[-4:])
                self.sigma_fixes = 0; self.stage = "plan"
                return "run", (0.0, 0.0, 0.0)
            self.fatal = True
            c.counts["sigma_limit_stops"] = c.counts.get("sigma_limit_stops", 0) + 1
            c.event("sigma_limit_stop", xy=_r(p), sigma=round(c.own_sigma(), 3), recovery=self.rec_log[-4:])
            return "fail", (f"localisation cannot establish a safe route: {c.walk_gate() or 'walk gate'} "
                            f"after stationary fixes and the sensor-only recovery ({out_}); stopped in place, waiting and reporting")
        gate = self._safety_gate(t, p)
        if gate is not None:
            return gate
        if self.stage == "backup":
            c._slow_phase = True
            if t - self.backup_t0 > 1.6:
                self.stage = "plan"
            return "run", (-0.3, 0.0, 0.0)
        if self.stage == "anchor_turn":                           # look elsewhere (+90 deg in place) for more static structure
            ta = c.turn_admission()
            if not ta["ok"]:                                      # no rotation: re-anchor from the current heading only
                c.event("turn_refused", where="anchor_turn", **ta)
                c.anchor_request(c._anchor_why + " (turn refused: stationary)"); self.stage, self.anchor_t0 = "anchor", t
                self.anchor_tries = 4
                return "run", (0.0, 0.0, 0.0)
            e_ = _wrap(self.anchor_yaw - yaw)
            if abs(e_) < 0.1 or t - self.anchor_t0 > 8.0:
                c.anchor_request(c._anchor_why + f" (view {self.anchor_tries + 1})"); self.stage, self.anchor_t0 = "anchor", t
                return "run", (0.0, 0.0, 0.0)
            return "run", (0.0, 0.0, math.copysign(max(0.4, min(0.9, 1.5 * abs(e_))), e_))
        if self.stage == "people_wait":                           # stand still while perceived people clear the way
            if t - self.pw_t < 2.0:
                return "run", (0.0, 0.0, 0.0)
            self.stage = "plan"
        if self.stage == "anchor":                                # stand still for one static-structure re-anchoring attempt
            c._slow_phase = False
            if not c.anchor_busy() and t - self.anchor_t0 > 0.2:
                m_ = c.anchor_result()
                self.anchor_tries = getattr(self, "anchor_tries", 0) + 1
                if (not m_.get("ok") and self.anchor_tries < 4 and c.nearest_person(p)[0] >= c.disk_m + c.own_sigma()
                        and "SAM 3" not in str(m_.get("reason")) and c.walk_gate() is None):
                    self.stage, self.anchor_yaw, self.anchor_t0 = "anchor_turn", _wrap(yaw + math.pi / 2), t
                    return "run", (0.0, 0.0, 0.0)
                self.anchor_tries = 0
                self.stage = self.after_anchor
                if self.stage == "plan":
                    return "run", (0.0, 0.0, 0.0)
                if self.stage == "done":
                    return "done", None
            if t - self.anchor_t0 > 10.0:
                self.stage = self.after_anchor
                if self.stage == "plan":
                    return "run", (0.0, 0.0, 0.0)
                if self.stage == "done":
                    return "done", None
            else:
                return "run", (0.0, 0.0, 0.0)
        if self.stage == "plan":
            if np.linalg.norm(self.goal - p) < 0.15:
                self.wps = []
            else:
                r = c.planner.astar(p, self.goal, c.people_xy(), c.people_radius())
                if r is None and c.people_xy() and c.planner.astar(p, self.goal, (), c.people_radius()) is not None:
                    # only perceived people block the way: stand still (stopping is safe) and let them move, re-plan every 2 s
                    self.people_wait_t0 = getattr(self, "people_wait_t0", None) or t
                    if t - self.people_wait_t0 <= c.people_wait_s:
                        if t - getattr(self, "people_wait_ev_t", -1e9) > 5.0:
                            self.people_wait_ev_t = t
                            c.event("waiting_for_people", xy=_r(p), goal=_r(self.goal), people=[_r(q) for q in c.people_xy()][:6], waited_s=round(t - self.people_wait_t0, 1))
                        self.stage, self.pw_t = "people_wait", t        # 2 s still, then re-plan
                        return "run", (0.0, 0.0, 0.0)
                    return "fail", f"path to {_r(self.goal, 2)} blocked by perceived people for {c.people_wait_s:.0f} s (waited in place)"
                if r is not None:
                    self.people_wait_t0 = None
                if r is None:
                    if getattr(c.body, "lidar", None) is not None and getattr(self, "nopath_waits", 0) < 2:
                        self.nopath_waits = getattr(self, "nopath_waits", 0) + 1     # wait in place, stationary fix, replan
                        c.event("no_path_wait", xy=_r(p), sigma=round(c.own_sigma(), 3), wait=self.nopath_waits)
                        c.anchor_request(f"no path (sigma {c.own_sigma():.2f} m): stationary fix"); c.last_anchor_t = t
                        self.stage, self.after_anchor, self.anchor_t0 = "anchor", "plan", t
                        return "run", (0.0, 0.0, 0.0)
                    return "fail", f"no path to {_r(self.goal, 2)} on prior + observed map"
                self.wps = [np.array(w) for w in r[0]]
                self.plan_B = c.planner.blocked(c.people_xy(), c.people_radius())      # what the path was planned around
                self.legs.append({"waypoints": [_r(w) for w in self.wps], "astar_len_m": round(r[1], 2)})
            self.best = (1e9, 9.0, t); self.stage = "nav"
        last_fix = c.last_still_fix_t if getattr(c.body, "lidar", None) is not None else c.last_anchor_t
        if self.stage == "nav" and self.wps and not c.anchor_busy() and t - last_fix > 12.0 and c.nearest_person(p)[0] >= c.disk_m + c.own_sigma():
            why = None
            if c.own_sigma() > c.anchor_sigma_trigger:
                why = f"sigma {c.own_sigma():.2f} m > {c.anchor_sigma_trigger}"
            elif c.own_sigma() > c.anchor_before_pass_sigma and c.person_disk_ahead([p] + list(self.wps), 1.2):
                why = f"before passing a person (sigma {c.own_sigma():.2f} m)"
            if why:
                c.anchor_request(why); c.last_anchor_t = t
                self.stage, self.after_anchor, self.anchor_t0 = "anchor", "plan", t
                return "run", (0.0, 0.0, 0.0)
        if self.stage == "nav" and self.wps and t - getattr(self, "_chk_t", -1e9) >= 1.0:
            self._chk_t = t
            inside_now = c.nearest_person(p)[0] < c.disk_m + c.own_sigma()
            if inside_now and getattr(self, "pass_sigma", None) is None:
                self.pass_sigma = c.own_sigma()                    # passing clearance decided at entry; committed for this pass
                c.event("pass_start", xy=_r(p), sigma=round(self.pass_sigma, 3))
            elif not inside_now and getattr(self, "pass_sigma", None) is not None:
                c.event("pass_end", xy=_r(p), sigma=round(c.own_sigma(), 3)); self.pass_sigma = None
            c._pass_sigma = getattr(self, "pass_sigma", None)
            hit = c.path_blocked([p] + list(self.wps), since=getattr(self, "plan_B", None))
            if hit is not None and t - getattr(self, "_replan_t", -1e9) >= 2.0:
                self._replan_t = t; self.replans = getattr(self, "replans", 0) + 1
                c.event("replan_blocked_path", xy=_r(p), at=_r(hit), replans=self.replans)
                self.stage = "plan"
                return "run", (0.0, 0.0, 0.0)
        if self.stage == "nav":
            if not self.wps:
                self.stage = "turn" if self.yaw is not None else "done"
            else:
                w = self.wps[0]; d = w - p; dist = float(np.linalg.norm(d))
                e_now = abs(_wrap(math.atan2(d[1], d[0]) - yaw))
                bd, be, bt = self.best
                if dist < bd - 0.1 or e_now < be - 0.15:
                    self.best = (min(dist, bd), min(e_now, be), t)
                elif t - bt > 8.0:
                    self.backups += 1
                    c.event("stuck", xy=_r(p), waypoint=_r(w), backups=self.backups)
                    c.request_map_frame(force=True)
                    if self.backups > 3:
                        return "fail", "stuck (no progress after 3 back-ups)"
                    self.stage, self.backup_t0 = "backup", t
                    return "run", (0.0, 0.0, 0.0)
                if dist < (0.12 if len(self.wps) == 1 else 0.22):
                    self.wps.pop(0); self.best = (1e9, 9.0, t)
                    return "run", (0.0, 0.0, 0.0)
                e = _wrap(math.atan2(d[1], d[0]) - yaw)
                dp, up = c.nearest_person(p)
                inside = dp < c.disk_m + c.own_sigma()                 # inside someone's 0.5 m disk (+ sigma): pass slowly, no turning in place
                c._slow_phase = bool(inside)
                if inside:
                    c.counts["passing_ticks"] = c.counts.get("passing_ticks", 0) + 1
                    if dp < getattr(self, "min_person_m", 9.0):
                        self.min_person_m = dp
                if abs(e) > 0.6:
                    if inside:
                        hv = np.array([math.cos(yaw), math.sin(yaw)])
                        if float(hv @ up) < 0.0:                       # facing away from the person: arc out slowly
                            return "run", (c.pass_speed, 0.0, float(np.clip(1.2 * e, -0.5, 0.5)))
                        return "run", (-c.pass_speed, 0.0, 0.0)         # facing the person: back out of the disk first
                    ta = c.turn_admission()
                    if not ta["ok"] and str(ta.get("reason") or "").startswith("live lidar return"):
                        return self._turn_room(t, p, ta)                # no turning here: walk straight to where a turn is allowed
                    self.room = None
                    return "run", (0.0, 0.0, math.copysign(max(0.4, min(1.0, 1.6 * abs(e))), e))
                vx = min(0.55, 0.9 * dist + 0.1) * max(0.0, math.cos(e)); wz = float(np.clip(2.0 * e, -1.0, 1.0))
                if inside:
                    vx, wz = min(vx, c.pass_speed), float(np.clip(wz, -0.5, 0.5))
                final = len(self.wps) == 1 and dist < 0.6          # last metres onto a mapped goal pose (dock by a wall)
                c._final_approach = final
                lc = c.live_check(vx, wz)
                live_stop = bool(lc and lc["stop"])
                if live_stop or (not final and c.depth_guard()):
                    if self.guard_t0 is None:
                        self.guard_t0 = t; c.event("depth_guard_stop", xy=_r(p), source="lidar" if live_stop else "head depth",
                                                   live=lc if live_stop else None)
                    elif t - self.guard_t0 > 3.0:
                        c.request_map_frame(force=True); self.guard_t0 = None; self.backups += 1
                        if self.backups > 3:
                            return "fail", "blocked ahead (head depth) after 3 back-ups"
                        self.stage, self.backup_t0 = "backup", t
                    return "run", (0.0, 0.0, wz)
                self.guard_t0 = None
                return "run", (vx, 0.0, wz)
        if self.stage == "turn":
            e = _wrap(math.radians(self.yaw) - yaw)
            if self.turn_t0 is None:
                self.turn_t0 = t
            if abs(e) < 0.08 or t - self.turn_t0 > 10.0:
                self.stage = "done"
            else:
                return "run", (0.0, 0.0, math.copysign(max(0.4, min(0.9, 1.5 * abs(e))), e))
        if not getattr(self, "anchored_end", False) and getattr(c.body, "odom", None) is not None and c.nearest_person(pose[:2])[0] >= c.disk_m:
            self.anchored_end = True                                # every stop: one re-anchoring attempt on static structure
            c.anchor_request("stopped at goal"); self.stage, self.after_anchor, self.anchor_t0 = "anchor", "done", t
            return "run", (0.0, 0.0, 0.0)
        return "done", None


class SurveyTask:
    """survey(targets=[region ids]): explore the regions with next-best views on the OBSERVED map, scan people and tables
    at every view (worker thread), report anonymous persons, observed tables and explored coverage."""

    def __init__(self, ctl, cmd, max_views, done_coverage=0.9):
        self.c, self.cmd = ctl, cmd
        self.seq = str(cmd.get("seq"))
        pr = cmd.get("params") or {}
        tg = pr.get("targets") or ["seating_area"]
        self.targets = [tg] if isinstance(tg, str) else list(tg)
        self.max_views, self.done_cov = int(pr.get("max_views") or max_views), done_coverage
        self.views, self.plan_log, self.scans, self.skipped = [], [], [], []
        self.stage, self.nav, self.fut, self.t0, self.vi = "plan", None, None, None, 0
        self.cov0 = {r: ctl.obs.coverage(r) for r in self.targets}
        self.seats_done = set()
        self.region_seats = {i for i, s_ in enumerate(ctl.prior.seats)
                             if any(b[0] <= s_["pos"][0] <= b[2] and b[1] <= s_["pos"][1] <= b[3] for b in (ctl.prior.regions[r] for r in self.targets))}
        self.path_m, self.last_xy = 0.0, None
        la = pr.get("look_at")                          # survey(look_here=true, look_at=[x, y]): first scan from where it stands
        self.look_at = [float(la[0]), float(la[1])] if isinstance(la, (list, tuple)) and len(la) >= 2 else None
        self.look_here = bool(pr.get("look_here")) or self.look_at is not None

    def step(self, t):
        c = self.c
        pose = c.body.pose()
        if self.t0 is None:
            self.t0 = t; self.start = pose
            self.dist0 = float(getattr(getattr(c.body, "odom", None), "dist", 0.0) or 0.0)
        if self.last_xy is not None:
            self.path_m += float(np.linalg.norm(pose[:2] - self.last_xy))
        self.last_xy = pose[:2].copy()
        budget = 60.0 + 80.0 * self.max_views
        if t - self.t0 > budget and self.stage not in ("scan_wait", "describe_wait"):
            return self.report(t, timeout=f"survey budget {budget:.0f} sim s used")
        if self.stage == "plan":
            hb = c.approach_handback(self)
            if hb:                                       # between views only: hand the turn back to the planner (F6-6)
                return self.report(t, timeout=hb)
            cov = {r: c.obs.coverage(r) for r in self.targets}
            seats_left = self.region_seats - self.seats_done
            if self.vi >= self.max_views or (self.vi > 0 and all(v >= self.done_cov for v in cov.values()) and not seats_left):
                return self.report(t)
            above_gate = c.walk_gate() is not None             # fail-closed: unknown / non-finite sigma counts as above
            if above_gate and self.vi > 0:               # R5 (e2ediag_3a): no walking viewpoints above the 0.60 m sigma gate
                return self.report(t, timeout=f"{c.walk_gate()}: standing view only, no walking views")
            if above_gate and not self.look_here:
                self.look_here = True
                self.standing_only = f"{c.walk_gate()} at the start: one standing view, no walking views"
                c.event("survey_standing_only", reason=c.walk_gate())
            if self.look_here and self.vi == 0:          # view 0: here, facing look_at (or the current heading); no walking
                yaw_ = (math.degrees(math.atan2(self.look_at[1] - pose[1], self.look_at[0] - pose[0])) if self.look_at
                        else math.degrees(pose[2]))
                v0 = {"xy": _r(pose[:2]), "yaw_deg": float(yaw_), "gain": 0.0, "here": True}
                self.plan_log.append({"after_views": 0, "chosen": v0, "objective": "look from the current position (look_here)",
                                      "look_at": self.look_at})
                if above_gate:                           # standing view at the current heading: no navigator (no gate holds, no turns)
                    v0["yaw_deg"] = float(math.degrees(pose[2]))
                    self.views.append(v0); self.stage, self.settle_t = "settle", t
                else:
                    self.views.append(v0); self.nav = _Nav(c, v0["xy"], v0["yaw_deg"]); self.stage = "go"
                c.event("view_planned", view=0, **v0)
                return None
            v, info = c.planner.next_views(self.targets, pose[:2], c.people_xy(), k=6, seats_done=self.seats_done,
                                           people_radius=c.people_radius())
            failed = [np.asarray(s_["xy"], float) for s_ in self.skipped if s_.get("xy") is not None]
            v = [x for x in (v or []) if all(np.linalg.norm(np.asarray(x["xy"], float) - f) > 0.5 for f in failed)][:1]
            self.plan_log.append({"after_views": self.vi, "coverage_observed": cov, "seats_left": len(seats_left), **info, "chosen": v[0] if v else None,
                                  "excluded_failed_views": len(failed)})
            if not v:
                return self.report(t)
            self.views.append(v[0]); self.nav = _Nav(c, v[0]["xy"], v[0]["yaw_deg"]); self.stage = "go"
            c.event("view_planned", view=self.vi, **v[0])
        if self.stage == "go":
            st, out = self.nav.step(t, pose)
            if st == "run":
                c.drive(*out); return None
            c.drive(0, 0, 0)
            if st == "fail":
                if getattr(self.nav, "fatal", False):              # stopped for safety: do not walk to further views
                    self.fatal_reason = out; c.event("survey_stopped", view=self.vi, reason=out)
                    return self.report(t, timeout=out)
                self.skipped.append({"view": self.vi, "reason": out, "xy": list(self.views[-1]["xy"]) if self.views else None})
                c.event("view_skipped", view=self.vi, reason=out)
                self.vi += 1; self.stage = "plan"; return None
            self.stage, self.settle_t = "settle", t
        if self.stage == "settle":
            c.drive(0, 0, 0)
            if t - self.settle_t > 1.2:
                fr = c.capture()
                if fr is None:
                    if t - self.settle_t > 5.0:
                        self.skipped.append({"view": self.vi, "reason": "no camera frame"}); self.vi += 1; self.stage = "plan"
                    return None
                self.fut = c.submit(scan_job, c.perc, c.body.process, c.body.K, fr, f"cmd{self.seq}_view{self.vi}", c.ev_dir, c.prior)
                self.fut_t = time.time(); self.stage = "scan_wait"
            return None
        if self.stage == "scan_wait":
            c.drive(0, 0, 0)
            if not self.fut.done():
                if time.time() - self.fut_t > c.worker_timeout_s:
                    self.skipped.append({"view": self.vi, "reason": f"perception worker > {c.worker_timeout_s:.0f} s"}); self.vi += 1
                    c.reset_perception_pool(f"scan worker > {c.worker_timeout_s:.0f} s at view {self.vi - 1}")
                    self.stage = "plan"
                return None
            try:
                sc = self.fut.result()
            except Exception as e:
                sc = {"tag": f"cmd{self.seq}_view{self.vi}", "error": f"worker: {type(e).__name__}: {e}", "dets": [], "tables": []}
            if sc.get("map_points") is not None:
                c.obs.integrate(sc["origin"], sc["map_points"])
            if sc.get("pose") is not None and not sc.get("error"):
                self.seats_done |= c.planner.seats_seen_from(sc["pose"])
            sc["planned_view"] = self.views[self.vi] if self.vi < len(self.views) else None
            self.scans.append(sc)
            if not sc.get("error"):                       # perceptionGaps 1: this view's persons (SAM 3 + VLM + depth) as sightings now
                c._note_people([d["xy"] for d in sc.get("dets", []) if d.get("accepted") and d.get("xy")], float(sc.get("sim_t") or t), source="scan",
                             confirmed=True)
                c._note_tables(sc)                          # livePerception: the view is a high-priority camera-agent frame
                c._live_ingest({"sim_t": sc.get("sim_t"), "people": _scan_people(sc)}, "scan")
            c.event("scan", tag=sc.get("tag"), persons=sum(1 for d in sc.get("dets", []) if d.get("accepted")),
                    tables=sum(1 for d in sc.get("tables", []) if "xy" in d), error=sc.get("error"))
            err_ = str(sc.get("error") or "")
            if err_.startswith("SAM 3") or err_.startswith("worker"):
                c.people_down(t)                                   # no person masks: no walking to the next view
                self.fatal_reason = f"people perception unavailable at view {self.vi} ({err_[:160]}); stopped walking and reporting"
                c.event("survey_stopped", view=self.vi, reason=self.fatal_reason); self.vi += 1
                return self.report(t, timeout=self.fatal_reason)
            if not err_:
                c.people_up()
            self.vi += 1; self.stage = "plan"; return None
        if self.stage == "describe_wait":
            c.drive(0, 0, 0)
            if not self.fut.done() and time.time() - self.fut_t < c.worker_timeout_s:
                return None
            try:
                descs = self.fut.result() if self.fut.done() else [None] * len(self.persons)
            except Exception:
                descs = [None] * len(self.persons)
            for p_, d_ in zip(self.persons, descs):
                if not p_.get("appearance") and d_:
                    p_["appearance"], p_["appearance_source"] = d_, f"VLM description ({c.perc.vlm})"
            return self.finish(t)
        return None

    def report(self, t, timeout=None):
        c = self.c
        self.timeout = timeout
        self.persons, self.tables = fuse(self.scans, c.prior, pos_std=0.25 + c.own_sigma(), own_sigma=c.own_sigma_checked(),
                                         sigma_limit=c.sigma_walk_limit)
        crops = []
        for p_ in self.persons:
            b = p_["_best"]; sc = next((s for s in self.scans if b in s.get("dets", [])), None)
            if not p_.get("appearance") and sc is not None and sc.get("rgb") is not None:
                x0, y0, x1, y1 = b["crop"]; crops.append(np.ascontiguousarray(sc["rgb"][y0:y1, x0:x1]))
            else:
                crops.append(None)
        if any(cr is not None for cr in crops):
            perc = c.perc
            self.fut = c.submit(lambda cs: [perc.describe(x) if x is not None else None for x in cs], crops)
            self.fut_t = time.time(); self.stage = "describe_wait"
            return None
        return self.finish(t)

    def finish(self, t):
        c = self.c
        for p_ in self.persons:
            p_.setdefault("appearance_source", "VLM pointing attributes" if p_.get("appearance") else None)
            said = _posture_said(p_.get("appearance"))
            if said and p_.get("posture_source") != "VLM" and said != p_.get("posture"):
                p_["posture_depth"] = p_.get("posture")             # the VLM looked at the person: its stated posture wins over height
                p_["posture"], p_["posture_source"] = said, "VLM description (stated posture)"
        n_plan, n_scan = len(self.views), len(self.scans)
        errs = [s.get("error") for s in self.scans if s.get("error")]
        n_good = n_scan - len(errs)
        cov = {r: c.obs.coverage(r) for r in self.targets}
        fatal = getattr(self, "fatal_reason", None)
        # one view whose VLM confirmation failed (after one retry) no longer erases the survey: its SAM 3 detections stay
        # unconfirmed and unregistered, the view is listed below and as GO2-VIEW-UNCONFIRMED; the confirmed views count
        ok = (not fatal) and n_good >= 1 and n_good >= math.ceil(0.6 * max(1, n_plan))
        sk = {}
        for s_ in self.skipped:                                        # why views were skipped, for the host journal and the planner
            k_ = re.sub(r"\[[^\]]*\]", "[..]", str(s_.get("reason")))[:90]; sk[k_] = sk.get(k_, 0) + 1
        sk_txt = "; skipped views: " + ", ".join(f"{n} x {k_}" for k_, n in sk.items()) if sk else ""
        reason = None if ok else (fatal or (f"incomplete survey: {n_good}/{n_plan} planned views scanned without error"
                                            + (f"; errors: {errs[:2]}" if errs else "") + sk_txt + (f"; {self.timeout}" if self.timeout else "")))
        view_errors = [{"view": s.get("tag"), "error": str(s.get("error"))[:200]} for s in self.scans if s.get("error")]
        # what the scans could see (FOV + range + line of sight to mapped seats): input for departures in the team's memory agent
        vis_idx = set()
        for sc in self.scans:
            if sc.get("pose") is not None and not sc.get("error"):
                vis_idx |= c.planner.seats_seen_from(sc["pose"])
        visible = [_r(c.prior.seats[k]["pos"]) for k in sorted(vis_idx)]
        maps = c.obs.save(c.map_dir, f"cmd{self.seq}")
        persons = [{k: v for k, v in p_.items() if k != "_best"} for p_ in self.persons]
        pose = c.body.pose()
        facts = []
        for tb in self.tables:
            if tb["id"]:
                facts.append({"s": tb["id"], "p": "observed_at", "o": c.prior.region_of(tb["position"][:2]) or "cafe", "position": tb["position"],
                              "position_std": 0.15, "source": "perception",
                              "sensor": "go2 head D435i depth + SAM 3 'table' mask (median of the VISIBLE top surface, not the table centre)",
                              "id_source": "nearest mapped table (layout prior)", "observer": ROBOT})
        for r in self.targets:
            facts.append({"s": r, "p": "explored_fraction", "o": cov[r], "source": "perception", "sensor": "go2 head D435i depth (observed map)",
                          "observer": ROBOT})
            if ok:                                     # R8: the catalog effect inspected_by(targets, self), only for a successful survey
                facts.append({"s": r, "p": "inspected_by", "o": ROBOT, "source": "perception", "observer": ROBOT,
                              "sensor": f"go2 head D435i: {n_good} views scanned (SAM 3 + VLM + depth)"})
        measured = {"identity_owner": "go2_team", "persons": persons, "tables_observed": self.tables, "visible_seats_xy": visible,
                    "target_regions": list(self.targets), "planned_views": n_plan, "scanned_views": n_scan, "skipped": self.skipped,
                    "view_errors": view_errors, "stopped_for_safety": fatal,
                    "explored_map": {**c.obs.summary(self.targets), "coverage_before": self.cov0, "files": maps},
                    "view_plans": self.plan_log,
                    "go2": {"start": _r(self.start), "end": _r(pose), "path_m": round(self.path_m, 2),
                            "path_m_note": "sum of per-tick changes of the pose ESTIMATE (includes depth/lidar corrections and jitter); not used by sigma",
                            "leg_odometry_m": round(float(getattr(getattr(c.body, "odom", None), "dist", 0.0) or 0.0) - getattr(self, "dist0", 0.0), 2)},
                    "standing_only": getattr(self, "standing_only", None),
                    "handed_back": getattr(self, "handed_back", None),
                    "scans": [{k: v for k, v in s.items() if k not in ("rgb", "map_points", "origin")} for s in self.scans],
                    "inputs": c.inputs()}
        ev = [e for s in self.scans for e in s.get("evidence", [])] + list(maps.values())
        c.score(self.seq, persons, self.tables)
        fb = [{"id": "GO2-VIEW-UNCONFIRMED", "where": f"go2 survey view {v['view']}",
               "why": f"view not used for people: {v['error']}; its SAM 3 detections were not registered"} for v in view_errors]
        return c.result(ok, reason, facts, measured, ev, extra_fb=fb) if fb else c.result(ok, reason, facts, measured, ev)


class NavigateTask:
    def __init__(self, ctl, cmd):
        self.c, self.cmd = ctl, cmd
        pr_ = cmd.get("params") or {}
        tgt = pr_.get("target")
        self.target, self.held_s, self._last_t = tgt, 0.0, None
        if tgt in ctl.prior.tables and isinstance(pr_.get("goal"), (list, tuple)) and len(pr_["goal"]) == 3:
            xy, yaw = [float(pr_["goal"][0]), float(pr_["goal"][1])], float(pr_["goal"][2])     # pack approach pose at that table
        elif tgt in ctl.prior.docks:
            d = ctl.prior.docks[tgt]; xy, yaw = d["pose"][:2], d["pose"][2]
        elif tgt in ctl.safe_areas():
            xy, yaw = list(ctl.safe_areas()[tgt]["approach"][:2]), None
        else:
            b = ctl.prior.regions[tgt]
            xy, yaw = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], None
        self.nav = _Nav(ctl, xy, yaw, budget_s=120.0); self.goal = xy

    def step(self, t):
        c = self.c
        pose = c.body.pose()
        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        if c.speed_factor <= 0.0:                    # local hold: stand still, pause the navigator's clocks
            self.held_s += dt
            c.body.drive(0.0, 0.0, 0.0)
            return None
        st, out = self.nav.step(t - self.held_s, pose)
        if st == "run":
            c.drive(*out); return None
        c.drive(0, 0, 0)
        ok = st == "done"
        end = c.body.pose()
        gsrc = ("params.goal: waiting point chosen by the robot's team (core.clearance)" if isinstance((self.cmd.get("params") or {}).get("goal"), (list, tuple))
                else "layout prior (dock pose / region centre / safe area from the occupancy map)")
        measured = {"target": self.target, "goal_xy": _r(self.goal), "end": _r(end), "legs": self.nav.legs,
                    "min_person_edge_m_est": None if getattr(self.nav, "min_person_m", None) is None else round(self.nav.min_person_m, 3),
                    "replans": getattr(self.nav, "replans", 0), "recovery": getattr(self.nav, "rec_log", None),
                    "goal_source": gsrc, "explored_map": c.obs.summary(), "inputs": c.inputs()}
        facts = []
        if ok and end is not None:      # arrival from the robot's OWN pose estimate (leg odometry when enabled), with its sigma
            est = c.body.estimate() or {}
            facts.append({"s": ROBOT, "p": "near", "o": self.target, "position": [round(float(end[0]), 3), round(float(end[1]), 3), 0.0],
                          "position_std": float(est.get("sigma_xy_m") or 0.05), "source": "go2 own pose estimate at arrival",
                          "observer": ROBOT})
        return c.result(ok, None if ok else out, facts, measured, [])


# ============================================================================================ the controller
class LookAroundTask(SurveyTask):
    """look_around(look_at=[x, y]?, headings=N?): NO walking. Turns in place through headings covering 360 deg with the head
    D435i (each turn admitted by turn_admission before it starts and on every tick: 0.50 m disk + noise for live returns, + own sigma for remembered people; when the
    first needed turn is refused it still scans once at the current heading, without rotation), scans
    people and tables at every heading with the survey pipeline (SAM 3 + VLM confirmation + depth), and measures free space
    per 30 deg sector from the live L1 lidar + head depth taken at each heading. Reported in the robot frame at the end."""

    def __init__(self, ctl, cmd, max_views):
        pr = dict(cmd.get("params") or {})
        super().__init__(ctl, {**cmd, "params": {"targets": [], "max_views": 12}}, 12)
        n = pr.get("headings")
        try:
            n = int(float(n)) if n is not None else 0
        except Exception:
            n = 0
        fov = max(30.0, float(ctl.hfov) - 15.0)              # overlap between neighbouring views
        self.n_heads = int(min(12, max(1, n))) if n else int(math.ceil(360.0 / fov))
        la = pr.get("look_at")
        self.look_at = [float(la[0]), float(la[1])] if isinstance(la, (list, tuple)) and len(la) >= 2 else None
        self.look_here = False
        self.heads, self.range_sets, self.turn_refused = None, [], None
        self.stage = "next"

    def step(self, t):
        c = self.c
        pose = c.body.pose()
        if self.t0 is None:
            self.t0, self.start = t, pose
            self.dist0 = float(getattr(getattr(c.body, "odom", None), "dist", 0.0) or 0.0)
            y0 = (math.atan2(self.look_at[1] - pose[1], self.look_at[0] - pose[0]) if self.look_at else float(pose[2]))
            self.heads = [_wrap(y0 + 2.0 * math.pi * i / self.n_heads) for i in range(self.n_heads)]
        if self.stage in ("scan_wait", "describe_wait"):
            st = SurveyTask.step(self, t)
            if self.stage == "plan":                     # SurveyTask finished a scan and moved on: next heading
                self.stage = "next"
            return st
        if t - self.t0 > 60.0 + 40.0 * self.n_heads:
            return self.report(t, timeout=f"look_around budget {60.0 + 40.0 * self.n_heads:.0f} sim s used")
        if self.stage == "next":
            if self.vi >= len(self.heads):
                return self.report(t)
            hb = c.approach_handback(self)
            if hb:                                       # between headings only: hand the turn back to the planner (F6-6)
                return self.report(t, timeout=hb)
            self.target_yaw, self.turn_t0, self.stage = self.heads[self.vi], t, "turn"
        if self.stage == "turn":
            e = _wrap(self.target_yaw - float(pose[2]))
            if abs(e) < 0.08 or (t - self.turn_t0 > 10.0 and abs(e) < 0.35):
                self.stage, self.settle_t = "settle", t
                c.drive(0, 0, 0); return None
            if t - self.turn_t0 > 10.0:
                self.turn_refused = f"turn to heading {self.vi} not completed in 10 sim s (residual {math.degrees(e):.0f} deg)"
                return self.report(t, timeout=self.turn_refused)
            ta = c.turn_admission()                       # before the turn and on every tick while turning
            if not ta["ok"]:
                self.turn_refused = f"in-place turn to heading {self.vi} {'stopped' if getattr(self, '_turn_ok', False) else 'refused'}: {ta['reason']}"
                c.event("look_around_turn_refused", heading=self.vi, **ta)
                c.drive(0, 0, 0); c._recovery_motion = False
                if not self.scans and not self.views:     # nothing scanned yet: a stationary scan at the current heading, no rotation
                    self.heads = [float(pose[2])] + [None] * 0
                    self.target_yaw = float(pose[2]); self.stage, self.settle_t = "settle", t
                    self.stationary_only = True
                    return None
                return self.report(t, timeout=self.turn_refused)
            self._turn_ok = True
            c._recovery_motion = True                     # in-place rotation only (no translation)
            c.drive(0.0, 0.0, math.copysign(max(0.4, min(0.8, 1.5 * abs(e))), e))
            return None
        if self.stage == "settle":
            c.drive(0, 0, 0); c._recovery_motion = False; self._turn_ok = False
            if t - self.settle_t > 1.0:
                fr = c.capture()
                if fr is None:
                    if t - self.settle_t > 5.0:
                        self.skipped.append({"view": self.vi, "reason": "no camera frame"}); self.vi += 1; self.stage = "next"
                    return None
                live = [p_ for (tt, p_) in c.lidar_live if c.sim_t - tt <= 0.5]
                o = getattr(c.body, "odom", None)
                self.range_sets.append({"yaw": float(o.yaw) if o is not None else float(pose[2]), "pose": [float(v) for v in pose[:3]],
                                        "lidar": np.concatenate(live, 0) if live else np.zeros((0, 3))})
                self.views.append({"xy": _r(pose[:2]), "yaw_deg": round(math.degrees(self.target_yaw), 1), "gain": 0.0, "here": True})
                self.fut = c.submit(scan_job, c.perc, c.body.process, c.body.K, fr, f"cmd{self.seq}_look{self.vi}", c.ev_dir, c.prior)
                self.fut_t = time.time(); self.stage = "scan_wait"
            return None
        return None

    def report(self, t, timeout=None):
        c = self.c
        c._recovery_motion = False
        pose = c.body.pose()
        o = getattr(c.body, "odom", None)
        yaw_end = float(o.yaw) if o is not None else float(pose[2])
        P = []
        for rs in self.range_sets:                         # lidar at each heading, rotated into the end base frame (in-place turns)
            L = rs["lidar"]
            if len(L):
                a = rs["yaw"] - yaw_end; ca, sa = math.cos(a), math.sin(a)
                P.append(np.stack([ca * L[:, 0] - sa * L[:, 1], sa * L[:, 0] + ca * L[:, 1], L[:, 2]], 1))
        for sc in self.scans:                              # head depth (world through the own estimate) -> end base frame
            if sc.get("map_points") is not None and len(sc["map_points"]):
                P.append(to_base(sc["map_points"], [pose[0], pose[1], yaw_end]))
        P = np.concatenate(P, 0) if P else np.zeros((0, 3))
        ppl = [(*to_base([[q[0], q[1], 0.0]], [pose[0], pose[1], yaw_end])[0][:2], 0.25) for q in c.people_xy()]
        self.free_space = free_space_sectors(P, ppl, [float(pose[0]), float(pose[1]), yaw_end], c.prior, sigma_m=c.own_sigma_checked() or 0.0)
        self.walk_gate_now = c.walk_gate()
        self.free_n = {"lidar_points": int(sum(len(rs["lidar"]) for rs in self.range_sets)), "depth_frames": len(self.scans)}
        vis_idx = set()
        for sc in self.scans:
            if sc.get("pose") is not None and not sc.get("error"):
                vis_idx |= c.planner.seats_seen_from(sc["pose"])
        regs = sorted({c.prior.region_of(c.prior.seats[k]["pos"]) for k in vis_idx} - {None})
        self.targets = regs or [r for r in [c.prior.region_of(pose[:2])] if r]
        self.cov0 = {r: self.cov0.get(r, c.obs.coverage(r)) for r in self.targets}
        return SurveyTask.report(self, t, timeout=timeout)

    def finish(self, t):
        c = self.c
        sig = c.own_sigma()
        res = SurveyTask.finish(self, t)
        m = res.get("measured") or {}
        if sig > c.anchor_sigma_trigger and getattr(c.body, "lidar", None) is not None:
            # F5b-2: standing still after the look, re-anchor on static structure (stationary L1 revolutions, wide heading
            # search); serviced by _lidar_tick while idle too
            c.anchor_request(f"look_around end: sigma {sig:.2f} m > {c.anchor_sigma_trigger}")
            m["reanchor_requested"] = True
        for p_ in m.get("persons") or []:
            p_["position_std"] = round(0.25 + sig, 3)      # camera range + the robot's own pose sigma
        for f in res.get("facts") or []:
            if f.get("p") == "observed_at":
                f["position_std"] = round(0.15 + sig, 3)
        yaw_end = float(getattr(getattr(c.body, "odom", None), "yaw", 0.0) or c.body.pose()[2])
        m["free_space"] = {"frame": "robot base frame at the end of the look (0 deg = straight ahead, counter-clockwise +)",
                           "world_heading_deg": round(math.degrees(yaw_end), 1), "sim_t": round(c.sim_t, 2), "sectors": self.free_space,
                           "sources": "live L1 lidar at each heading + head D435i depth; labels from the layout prior via the own pose estimate",
                           "margins_widened_by_own_sigma_m": round(c.own_sigma_checked() or 0.0, 3),
                           "advance_now": ("refused: " + self.walk_gate_now) if self.walk_gate_now else "allowed by the walk gate (clearance still checked live)",
                           **self.free_n}
        m["views"] = [{"heading_world_deg": v.get("yaw_deg"), "persons": [
            {"xy": d.get("xy"), "range_m": d.get("range_m")} for d in (sc.get("dets") or []) if d.get("accepted")],
            "tables": [tb.get("mapped_id") for tb in (sc.get("tables") or []) if tb.get("xy")], "error": sc.get("error")}
            for v, sc in zip(self.views, self.scans)]
        m["walked"] = "none (in-place turns only)"
        m["turn_refused"] = self.turn_refused
        m["stationary_scan_only"] = bool(getattr(self, "stationary_only", False))
        m["own_sigma_m"] = round(sig, 3)
        m["go2"]["leg_odometry_m"] = round(float(getattr(getattr(c.body, "odom", None), "dist", 0.0) or 0.0) - self.dist0, 2)
        c.event("look_around_free_space", sectors=[[s_["bearing_deg"], s_["nearest_m"], s_["advance_m"], s_["bound"][:12]] for s_ in self.free_space])
        return res


class AdvanceTask:
    """advance(bearing_deg, distance_m <= 2): sensor-relative walk. Turns in place to the bearing (robot frame), then walks
    straight by waypoint following on its own odometry displacement, admitted and re-checked every 0.2 s on LIVE range data
    (L1 lidar + head depth, corridor_admission: pack passing, disk and people clearances, each widened by sigma_k x own
    sigma), at <= pass_speed. No map. Dhruv's 0.60 m walk gate applies like to every walk, fail-closed: refused at admission
    and stopped in motion when own sigma is unknown, not finite or above the gate (no sensor-relative exception). Stops early
    and reports the distance actually walked when the clearance or the gate would be lost."""

    def __init__(self, ctl, cmd):
        self.c, self.cmd = ctl, cmd
        pr = cmd.get("params") or {}
        self.bearing = float(pr.get("bearing_deg"))
        self.req = float(min(SENSOR_ENVELOPE["max_advance_m"], max(0.0, float(pr.get("distance_m")))))
        self.stage, self.t0, self.log = "admit", None, []
        self.walked, self.stop_reason, self.adm0 = 0.0, None, None

    def live_points(self):
        c = self.c
        live = [p_ for (tt, p_) in c.lidar_live if c.sim_t - tt <= c.live_window_s]
        P = [np.concatenate(live, 0)] if live else []
        dep = getattr(c.body, "last_depth_m", None)
        if dep is not None and c.sim_t - getattr(c, "_adv_dep_t", -1e9) > 0.0:
            try:
                Pw = backproject(dep, c.body.K, c.body.T_wc(), stride=8)
                Pw = Pw[np.isfinite(Pw).all(1)]
                pose = c.body.pose()
                P.append(to_base(Pw, [pose[0], pose[1], pose[2]]))
            except Exception:
                pass
        return np.concatenate(P, 0) if P else np.zeros((0, 3)), len(live)

    def people(self):
        c = self.c
        pose = c.body.pose()
        return [(*to_base([[q[0], q[1], 0.0]], [pose[0], pose[1], pose[2]])[0][:2], 0.25) for q in c.people_xy()]

    def fail(self, why, extra=None):
        c = self.c; c._recovery_motion = False
        return c.result(False, why, [], self.measured(extra), [])

    def measured(self, extra=None):
        return {"mode": "sensor-relative advance (live L1 lidar + head depth; no map); 0.60 m walk gate applies, fail-closed", "bearing_deg": self.bearing,
                "requested_m": self.req, "admission": self.adm0, "walked_m": round(self.walked, 3), "stop_reason": self.stop_reason,
                "clearance_log": self.log[-40:], "own_sigma_m": round(self.c.own_sigma(), 3), **(extra or {})}

    def step(self, t):
        c = self.c
        o = getattr(c.body, "odom", None)
        if self.t0 is None:
            self.t0 = t
        if o is None:
            return self.fail("advance needs the robot's own odometry (sensor-relative motion)")
        if getattr(c.body, "lidar", None) is None:
            return self.fail("advance needs the live L1 lidar (clearance is measured, not mapped)")
        down = c.people_down_for(t)
        if down is not None and down > c.people_down_max_s:
            return self.fail(f"people perception (SAM 3) unavailable for {down:.0f} s: person clearances cannot be kept")
        gate = c.walk_gate()
        sig = c.own_sigma_checked() or 0.0
        if gate is not None:
            self.log.append({"t": round(t, 2), "stage": self.stage, "walk_gate": gate, "walked_m": round(self.walked, 3)})
            c.event("advance_walk_gate", stage=self.stage, reason=gate, walked_m=round(self.walked, 3))
            if self.stage in ("walk",):
                self.stop_reason = f"stopped in motion: walk gate ({gate})"
                return self.finish(gate_stop=True)
            self.stop_reason = f"refused: walk gate ({gate})"
            return self.fail(self.stop_reason)
        if t - self.t0 > 30.0 + self.req / 0.1:
            self.stop_reason = "time budget used"; return self.finish()
        if self.stage == "admit":
            P, nl = self.live_points()
            if nl == 0:
                if t - self.t0 < 2.0:
                    return None                      # wait for the first live scans
                return self.fail("no live lidar scan in the last 2 s")
            adm = corridor_admission(P, self.bearing, self.req, self.people(), sigma_m=sig)
            self.adm0 = adm
            self.log.append({"t": round(t, 2), "stage": "admit", **{k: adm[k] for k in ("admitted_m", "limit", "nearest_ahead_m", "nearest_beside_m", "n_points", "people")}})
            c.event("advance_admission", **adm)
            if adm["admitted_m"] < 0.10:
                self.stop_reason = f"refused: live clearance admits {adm['admitted_m']:.2f} m along {self.bearing:.0f} deg ({adm['limit']})"
                return self.fail(self.stop_reason)
            yaw = float(o.yaw)
            self.heading = _wrap(yaw + math.radians(self.bearing))
            if abs(math.radians(self.bearing)) > math.radians(5.0):
                ta = c.turn_admission()
                if not ta["ok"]:
                    self.stop_reason = f"refused: in-place turn not admitted ({ta['reason']})"
                    c.event("turn_refused", where="advance", **ta)
                    return self.fail(self.stop_reason)
                self.stage, self.turn_t0 = "turn", t
            else:
                self.stage = "start"
        if self.stage == "turn":
            e = _wrap(self.heading - float(o.yaw))
            ta = c.turn_admission()
            if not ta["ok"]:
                c.drive(0, 0, 0); c._recovery_motion = False
                self.stop_reason = f"turn stopped: {ta['reason']}"
                c.event("turn_refused", where="advance_turning", **ta)
                return self.fail(self.stop_reason)
            if abs(e) < 0.05 or t - self.turn_t0 > 10.0:
                c.drive(0, 0, 0); c._recovery_motion = False
                self.stage, self.settle_t = "settle", t; return None
            c._recovery_motion = True
            c.drive(0.0, 0.0, math.copysign(max(0.35, min(0.8, 1.5 * abs(e))), e)); return None
        if self.stage == "settle":
            c.drive(0, 0, 0)
            if t - self.settle_t < 0.5:
                return None
            self.stage = "start"
        if self.stage == "start":
            P, _ = self.live_points()
            adm = corridor_admission(P, math.degrees(_wrap(self.heading - float(o.yaw))), self.req, self.people(), sigma_m=sig)
            self.goal = adm["admitted_m"]
            self.log.append({"t": round(t, 2), "stage": "start", **{k: adm[k] for k in ("admitted_m", "limit", "nearest_ahead_m", "nearest_beside_m")}})
            if self.goal < 0.10:
                self.stop_reason = f"refused after the turn: live clearance admits {self.goal:.2f} m ({adm['limit']})"
                return self.fail(self.stop_reason)
            self.x0, self.y0, self.chk_t, self.prog_t, self.prog_w = float(o.x), float(o.y), -1e9, t, 0.0
            self.stage = "walk"
        if self.stage == "walk":
            hx, hy = math.cos(self.heading), math.sin(self.heading)
            self.walked = max(0.0, (float(o.x) - self.x0) * hx + (float(o.y) - self.y0) * hy)
            rem = self.goal - self.walked
            if rem <= 0.03:
                self.stop_reason = self.stop_reason or ("reached the admitted distance" if self.goal < self.req - 0.03 else "reached the requested distance")
                return self.finish()
            if t - self.chk_t >= 0.2:                       # continuous admission on the live data
                self.chk_t = t
                P, nl = self.live_points()
                adm = corridor_admission(P, math.degrees(_wrap(self.heading - float(o.yaw))), rem, self.people(), sigma_m=sig)
                if len(self.log) < 400:
                    self.log.append({"t": round(t, 2), "walked_m": round(self.walked, 3), "admitted_m": adm["admitted_m"], "limit": adm["limit"][:80],
                                     "nearest_ahead_m": adm["nearest_ahead_m"], "nearest_beside_m": adm["nearest_beside_m"]})
                if nl == 0 or adm["admitted_m"] < 0.03:
                    self.stop_reason = ("stopped early: no live lidar scan" if nl == 0 else
                                        f"stopped early: live clearance lost ahead ({adm['limit']})")
                    return self.finish()
                self.goal = min(self.goal, self.walked + adm["admitted_m"])
            if self.walked - self.prog_w > 0.02:
                self.prog_w, self.prog_t = self.walked, t
            elif t - self.prog_t > 6.0:
                self.stop_reason = "stopped early: no progress for 6 sim s (live range guard holding)"
                return self.finish()
            e = _wrap(self.heading - float(o.yaw))
            c.drive(min(c.pass_speed, 0.2, 0.25 + rem), 0.0, float(np.clip(1.5 * e, -0.3, 0.3)))
            return None
        return None

    def finish(self, gate_stop=False):
        c = self.c
        c.drive(0, 0, 0); c._recovery_motion = False
        ok = self.walked >= 0.05 and not gate_stop
        c.event("advance_done", walked_m=round(self.walked, 3), requested_m=self.req, reason=self.stop_reason)
        return c.result(ok, None if ok else f"advance walked {self.walked:.2f} m: {self.stop_reason}", [], self.measured(), [])


class Go2CafeController:
    robot, skills = ROBOT, SKILLS

    def __init__(self, body, exec_dir, prior: Optional[MapPrior] = None, perceiver: Optional[Perceiver] = None, max_views: int = 5,
                 map_period_s: float = 0.5, worker_timeout_s: float = 180.0):
        self.body = body
        self.exec_dir = Path(exec_dir)
        self.ev_dir, self.map_dir, self.score_dir = self.exec_dir / "evidence", self.exec_dir / "map", self.exec_dir / "scoring"
        self.prior = prior or MapPrior()
        self.obs = ObservedMap(self.prior)
        self.perc = perceiver or Perceiver()
        self.hfov = float(body.hfov_deg)
        self.planner = Planner(self.prior, self.obs, self.hfov)
        self.max_views, self.map_period, self.worker_timeout_s = max_views, map_period_s, worker_timeout_s
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="go2-perception")
        self.watch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="go2-scan-watch")      # perceptionGaps 2
        self.scan_watch_s = float(os.environ.get("CROSSBOT_GO2_SCAN_WATCH_S", "2.0"))                   # 0 disables
        self.ready_now = False
        self.watch_fut, self.watch_fut_t, self.last_watch_t = None, 0.0, -1e9   # scan-time watch: own future + bookkeeping
        # livePerception (Dhruv 2026-11-29 03:32): the camera agent, always on (idle, walking, survey). Its own worker; the control
        # step only hands it the latest frame and drains finished results (never waits). Its SAM 3 calls are the scheduler's lowest
        # priority (latest frame wins); a safety person check or a scan frame in the same period stands in for its own call.
        self.live_on = os.environ.get("CROSSBOT_GO2_LIVE_PERCEPTION", "1") != "0"
        self.live_period_s = float(os.environ.get("CROSSBOT_GO2_LIVE_PERIOD_S", "0.5"))     # 2 frames per sim s
        self.tracker = PersonTracker()
        self.live_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="go2-camera-agent")
        self.vlm_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="go2-cosmos-validate")
        self.vq = ValidationQueue(lambda crop: self.vlm_pool.submit(self.perc.validate, crop))
        self.live_fut, self.live_fut_t, self.last_live_t, self.last_frame_t = None, 0.0, -1e9, -1e9
        self.obs_tables: List[dict] = []                 # tables seen by scans (SAM 3 + depth): live table assignment
        self.live_latency: List[dict] = []               # per new track: frame time -> drained (sim s, wall s); for the report
        self.scan_watch_stall_s = 60.0                   # a watch check never lasts longer than its SAM 3 deadlines (15 + 25 s)
        self.task, self.active, self.events = None, None, []
        self.map_fut, self.last_map_t, self.last_fetch_t, self.sim_t = None, -1e9, -1e9, 0.0
        self.last_people: List[list] = []
        self.nav_people: List[dict] = []; self.people_fut = None; self.last_people_t = -1e9
        self.lidar_buf, self.lidar_fut, self.last_lidar_match_t, self._lidar_logged = [], None, -1e9, False
        self.lidar_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="go2-lidar-match")
        self.lidar_match_period, self.lidar_lag_m, self.lidar_min_range_m = 1.0, 0.03, 0.5
        self.lidar_sigma_floor = {"lidar": 0.35, "lidar_still": 0.20}   # smallest floors with >= 90 % coverage per class
        self._lidar_still_req, self.lidar_still_fut, self._lidar_still_req_t, self.last_still_fix_t = False, None, -1e9, -1e9
        self.lidar_still_s, self._lidar_still_result = 2.0, None
        self.jump_gate_k, self.jump_confirm_s, self.jump_agree_m, self._jump_pending = 2.0, 4.0, 0.2, None
        # F7-7 (e2ediag_7): a jump is confirmed only by an INDEPENDENT match: the other sensor family (lidar vs head camera) or
        # the same family from another viewpoint (moved >= jump_indep_m or turned >= jump_indep_deg); the same camera from the
        # same spot repeats the same ambiguity (933.5 s: head_depth confirmed by head_depth 2 s earlier, -0.84/+0.75 m, wrong)
        self.jump_indep_m, self.jump_indep_deg = 0.30, 20.0
        # F7-7: a correction larger than unconfirmed_jump_m that no independent match confirmed restarts sigma at no less than
        # unconfirmed_sigma_frac of its size (either the prior or the match is wrong by about that much), not at the match's 0.15 m
        self.unconfirmed_jump_m, self.unconfirmed_sigma_frac = 0.30, 0.5
        # F7-7: a frame-to-frame depth correction may remove at most the leg distance plus vo_extra_m (a slip makes the legs
        # count MORE than the body moved); a larger one, or any while encoders/command/IMU verify standing still, is moving
        # scene content (e2ediag_7: 91 of 111 'slips' exceeded the leg distance + 5 cm, 67 with the legs still; 14.6 m applied)
        self.vo_extra_m = 0.05
        # F7-7: recovery wide-match window = recover_win_k * sigma (0.9 m .. recover_win_max_m); at 2.0 m the right offset
        # (+1.14, -2.40 m) sat on the window edge three times
        self.recover_win_k, self.recover_win_max_m = 3.0, 3.5
        # heading (F5b-2): matches correct yaw too; the stationary L1 fix searches +-3 sigma_yaw (3..20 deg); beyond +-3 deg a
        # correction needs a second agreeing match (yaw_agree_deg); sigma_yaw restarts at the 1 deg search step
        self.yaw_small_deg, self.yaw_agree_deg, self.yaw_match_sigma_deg, self.still_yaw_win_max = 3.05, 2.0, 1.0, 20.0
        self._pass_sigma = None; self.anchor_fut = None; self._anchor_pending = False; self._anchor_why = ""; self.last_anchor_t = -1e9; self._still_since = 0.0
        self.guard_stop_m = 0.6              # depth guard: stop when the nearest 3 % of the central view is closer than this
        self.disk_m, self.pass_clear_m = 0.5, 0.3   # clearance disk (stop/turn/wait) and passing clearance (Dhruv 2026-11-26 23:48)
        self.pass_speed = 0.2                       # m/s cap while inside a person's 0.5 m disk
        # seat/person passing envelope (F5b-3, Dhruv 14:36 option B): a live L1 return within disk_m + noise of the footprint
        # edge that lies near a mapped seat (seat_risk_r) or a remembered person (person_risk_r), both widened by the own
        # sigma (map-referenced) and the lidar noise, means: at most pass_speed, straight heading, no turns or sideways
        # steps; if a straight pass cannot be kept (blocked, or the course closes on such a return ahead) the Go2 stops.
        # In-place turns that turn_admission admits are allowed inside the envelope (Dhruv 2026-11-28 15:35, option a)
        self.seat_risk_r, self.person_risk_r = 0.45, 0.30
        self.approach_dist_m, self.approach_closing_mps = 2.5, 0.2   # F6-6 hand-back: person within 2.5 m, closing >= 0.2 m/s
        self.envelope_wz_max = 0.3                   # rad/s heading corrections allowed inside the envelope (lighter rules, Dhruv 15:58)
        self.turn_room_max_m = 1.2                  # straight walk (each way) to reach a place where an in-place turn is admitted
        # in-walk safety (go2team_1, 2026-11-27): sigma limit with stationary fixes, people-perception watchdog, live lidar range
        self.sigma_walk_limit = 1.0          # m: above this no translation; stop, stationary L1 fix, then fail and report
        # lighter Go2 rules (Dhruv 2026-11-28 15:58): walk limit 1.0 m (pack sigma_limit_by_robot.go2), walking above 0.6 m own
        # sigma at <= 0.3 m/s; people disks widened by at most person_sigma_cap; in-place turns need the swept body + noise only
        self.slow_walk_sigma, self.slow_walk_speed, self.person_sigma_cap = 0.6, 0.3, 0.3
        try:
            import yaml
            from crossbot.agents.team.core.clearance import sigma_limit as _sl
            _env = yaml.safe_load((REPO / "envs" / "coffee_lab" / "safety.yaml").read_text()) or {}
            self.sigma_walk_limit = float(_sl(_env, ROBOT))
            self.slow_walk_sigma = float(_env.get("go2_slow_walk_sigma_m", self.slow_walk_sigma))
            self.slow_walk_speed = float(_env.get("go2_slow_walk_speed", self.slow_walk_speed))
        except Exception:
            pass
        self.sigma_fix_max = 2               # stationary fixes tried before the recovery starts
        self.turn_min_returns = 100          # live L1 returns (height band, own body removed) needed to admit a rotation
        self.turn_wz_eps, self.walk_v_min, self.heading_corr_radius_m = 0.05, 0.05, 0.5   # command_kind thresholds
        self.recover_speed, self.recover_retrace_m, self.recover_still_s = 0.15, 2.0, 4.0
        self.people_wait_s = 25.0
        self.idle_watch_s = 2.0             # person check period while idle (no task)           # wait in place this long for perceived people to clear a path before a view is skipped   # retrace recovery: m/s cap and how far back along its own trail
        self.people_down_max_s = 6.0         # sim s of failing SAM 3 person checks tolerated while walking
        self._people_down_since, self._final_approach = None, False
        self.trail, self._recovery_motion = [], False   # own-estimate breadcrumbs; True during in-place turns of looks/recovery (no translation)
        self.lidar_live, self.live_window_s, self._live_ev_t = [], 0.35, -1e9
        self.counts = {"commands": 0, "map_frames": 0}
        self.sigma_verified_frac = 0.05      # sigma per metre of depth-confirmed motion
        self.sigma_unverified_frac = 0.12    # per metre the depth check could not confirm (turning, too few points); go2_a9: 11 %/m
        self.sigma_slow_frac = 0.18          # (kept for the record; folded into sigma_per_m)
        self.sigma_per_m = 0.18              # linear sigma growth per metre of leg motion since the last accepted anchor (go2_a13)
        self.anchor_sigma_trigger = 0.3      # re-anchor on static structure when own sigma exceeds this (and at every stop)
        self.anchor_before_pass_sigma = 0.1  # ... and before entering a person's disk when sigma exceeds this
        self.walk_match_max_dyaw_deg = 4.0   # continuous matching while walking: reject frames taken during faster turns
        self.walk_match_lag_m = 0.08         # sigma added to a walking match for the camera lag along the path
        self.sigma_slip_frac = 0.5           # per metre counted by the legs during a detected slip (go2_a1/a4: estimate ran 1-1.4 m ahead)
        self.ents: Dict[str, str] = {}
        self._force_map = False
        self.speed_factor = 1.0                  # set_speed(f): 0 = hold in place (local), else scales commanded velocities

    def body_pose_is_sim(self) -> bool:
        return getattr(self.body, "odometry", "sim") != "leg"

    def set_speed(self, factor: float) -> None:
        self.speed_factor = max(0.0, min(1.0, float(factor)))
        self.event("speed_factor", factor=self.speed_factor)

    # ---------------- contract ----------------
    def setup(self, stage, world, lab_frame) -> None:
        for d in (self.ev_dir, self.map_dir, self.score_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.body.setup(stage, world, lab_frame)
        self.hfov = self.planner.hfov = float(self.body.hfov_deg)
        if not self.body_pose_is_sim():
            d = self.prior.docks.get("go2_dock") or next((v for v in self.prior.docks.values() if v.get("robot") == ROBOT), None)
            self.body.odom_reset(float(d["pose"][0]), float(d["pose"][1]), math.radians(float(d["pose"][2])))
        self.ents = {"go2": self.body.root}
        try:
            for tid, prim in (self.body.find_ids(set(self.prior.tables)) or {}).items():
                self.ents[tid] = prim
        except Exception:
            pass
        self.event("setup", root=self.body.root, cameras=self.cameras(), lab_frame=(lab_frame or {}).get("name"))

    def entities(self) -> Dict[str, str]:
        return dict(self.ents)

    def cameras(self) -> list:
        return list(self.body.cameras())

    def safe_areas(self) -> Dict[str, Any]:
        """Open-floor safe areas from the occupancy map (core.clearance): recovery / restart walk targets."""
        if getattr(self, "_safe", None) is None:
            try:
                from crossbot.agents.team.core.clearance import safe_area_targets
                self._safe = safe_area_targets()
            except Exception:
                self._safe = {}
        return self._safe

    def ready(self) -> Dict[str, Any]:
        bound = self.body.ensure_bound()
        pose = self.body.pose() if bound else None
        dead = bool(bound and self.body.fallen())
        regions = sorted(self.prior.regions)
        return {"executor": EXECUTOR, "robot": ROBOT, "skills": list(SKILLS),
                "state": "failed" if dead else ("busy" if self.active else ("idle" if bound else "binding")),
                "go2_dead": dead, "busy": self.active is not None,
                "accepts": {"survey": {"targets": regions}, "navigate_to": {"target": regions + sorted(k for k, d in self.prior.docks.items() if d.get("robot") == ROBOT) + sorted(self.safe_areas())
                                                                         + sorted(self.prior.tables)}},
                "robot_pose_lab": [round(float(pose[0]), 3), round(float(pose[1]), 3), round(math.degrees(pose[2]), 1)] if pose is not None else None,
                "pose_source": POSE_SOURCE if self.body_pose_is_sim() else POSE_SOURCE_LEG, "pose_estimate": self.body.estimate(),
                "speed_factor": self.speed_factor, "frame": "coffee_lab", "entity_aliases": {},
                "explored": {r: self.obs.coverage(r) for r in regions}, "identity_owner": "go2_team",
                "person_observations": self.person_observations() if bound else [],
                "person_tracks": self.person_tracks() if bound else [],          # livePerception: the camera agent's tracks
                "fallbacks_standing": ([F7] if self.body_pose_is_sim() else [LDOCK]) + [L1] + ([GO2OBS] if getattr(self.body, "policy_obs", "sim") == "sim" else []), **({"bind_error": self.body.err} if not bound and getattr(self.body, "err", None) else {})}

    def start(self, cmd: dict) -> Optional[dict]:
        self.counts["commands"] += 1
        self.active, self.task = cmd, None
        if not self.body.ensure_bound():
            return self.result(False, "Go2 articulation not bound yet (physics view not ready)", [], {}, [])
        if self.body.fallen():
            return self.result(False, f"go2 fell: {self.body.fall_reason()}", [], {}, [])
        sk, pr = cmd.get("skill"), cmd.get("params") if isinstance(cmd.get("params"), dict) else {}
        try:
            if sk == "survey":
                tg = pr.get("targets") or ["seating_area"]
                bad = [x for x in ([tg] if isinstance(tg, str) else tg) if x not in self.prior.regions]
                if bad:
                    return self.result(False, f"unknown regions {bad} (known {sorted(self.prior.regions)})", [], {}, [])
                self.task = SurveyTask(self, cmd, self.max_views)
            elif sk == "look_around":
                la = pr.get("look_at")
                if la is not None and not (isinstance(la, (list, tuple)) and len(la) >= 2 and all(isinstance(v, (int, float)) for v in la[:2])):
                    return self.result(False, f"look_around look_at must be [x, y] in metres, got {la!r}", [], {}, [])
                self.task = LookAroundTask(self, cmd, self.max_views)
            elif sk == "advance":
                try:
                    b_, d_ = float(pr.get("bearing_deg")), float(pr.get("distance_m"))
                except Exception:
                    return self.result(False, f"advance needs numeric bearing_deg and distance_m, got {pr!r}", [], {}, [])
                if not (math.isfinite(b_) and math.isfinite(d_)) or d_ <= 0.0:
                    return self.result(False, f"advance needs a finite bearing and a positive distance, got {pr!r}", [], {}, [])
                self.task = AdvanceTask(self, cmd)
            elif sk == "navigate_to":
                tgt = pr.get("target")
                if tgt in self.prior.tables and not (isinstance(pr.get("goal"), (list, tuple)) and len(pr["goal"]) == 3):
                    return self.result(False, f"navigate_to table {tgt!r} needs params.goal [x, y, yaw_deg] (the pack approach pose)", [], {}, [])
                if tgt not in self.prior.regions and tgt not in self.prior.docks and tgt not in self.prior.tables and tgt not in self.safe_areas():
                    return self.result(False, f"unknown navigate_to target {tgt!r}", [], {}, [])
                self.task = NavigateTask(self, cmd)
            else:
                return self.result(False, f"skill {sk!r} not offered by {EXECUTOR} (offers {list(SKILLS)})", [], {}, [])
        except Exception as e:
            return self.result(False, f"task init failed: {type(e).__name__}: {e}", [], {}, [],
                               extra_fb=[{"id": "GO2-EXC", "where": "go2 cafe start", "why": traceback.format_exc()[-500:]}])
        self.event("task_start", seq=cmd.get("seq"), skill=sk, params=pr)
        return None

    def step(self, sim_t: float, dt: float) -> Optional[dict]:
        self.sim_t = sim_t
        if self.task is None:
            # idle: keep perceiving (0eccc79's idle person watch never ran because this returned before _people_tick)
            if self.idle_watch_s and self.body.ensure_bound() and not self.body.fallen():
                if sim_t - self.last_fetch_t >= 0.1:
                    self.body.fetch_latest(); self.last_fetch_t = sim_t
                    self._localize(sim_t)
                self._people_tick(sim_t)
                self._live_tick(sim_t)
                self._lidar_tick(sim_t)
            return None
        if self.body.fallen():
            self.drive(0, 0, 0)
            return self.result(False, f"go2 fell: {self.body.fall_reason()}", [], {}, [])
        if sim_t - self.last_fetch_t >= 0.1:
            self.body.fetch_latest(); self.last_fetch_t = sim_t
            self._localize(sim_t)
        self._trail_tick()
        self._map_tick(sim_t)
        self._people_tick(sim_t)
        self._live_tick(sim_t)
        self._anchor_tick(sim_t)
        self._lidar_tick(sim_t)
        return self.task.step(sim_t)

    def _localize(self, sim_t: float) -> None:
        """Leg-odometry mode, every 0.5 s: align the robot's own depth points with the previous frame (heading from the IMU) and
        correct the translation the leg odometry counted wrongly (crossbot.sensors.depth_odometry). Slip check: a correction larger
        than half the leg displacement (+5 cm) is a slip event. Uncertainty: distance whose motion the depth check confirmed grows
        sigma at sigma_verified_frac per metre, distance it could not check (turning, too few points, rejected) at
        sigma_unverified_frac; calibrated against truth after runs only."""
        b = self.body
        o = getattr(b, "odom", None)
        if o is None or getattr(b, "last_depth_m", None) is None or sim_t - getattr(self, "_loc_t", -1e9) < 0.5:
            return
        self._loc_t = sim_t
        try:
            if getattr(self, "_vo", None) is None:
                from crossbot.sensors.depth_odometry import DepthTranslationOdometry
                self._vo = DepthTranslationOdometry(); self._ver, self._unver, self._slip, self._last_dist = 0.0, 0.0, 0.0, o.dist
                self._slow, self._s0 = 0.0, 0.05
            delta = max(0.0, o.dist - self._last_dist); self._last_dist = o.dist
            sv = getattr(b, "still_verified", None)
            still_now = bool(callable(sv) and sv())
            if still_now:
                # F5b-2: encoders, command and IMU verify the body is standing still; the leg distance counted meanwhile is
                # stance jitter (e2ediag_5b: 1 mm/s while the true position moved < 1 mm), so it does not grow sigma
                self.counts["still_leg_m"] = round(self.counts.get("still_leg_m", 0.0) + delta, 4)
                delta = 0.0
            pts = backproject(b.last_depth_m, b.K, b.T_wc(), stride=4)
            m = self._vo.update(pts, (o.x, o.y), o.yaw)
            slow = bool(getattr(self, "_slow_phase", False))   # passing inside a person's disk, arcing out or backing up
            if slow:
                self._slow += delta
            implausible = None
            if m is not None and m["ok"]:
                corr_ = math.hypot(m["dx"], m["dy"])
                if corr_ > delta + self.vo_extra_m:
                    # F7-7: the body cannot have moved further than the legs counted (+ vo_extra_m); with the legs still it moved
                    # not at all. Such a correction is people / moving content in the frame: not applied, the step stays unverified
                    implausible = corr_
            if implausible is not None:
                if not slow:
                    self._unver += delta
                self.counts["depth_implausible"] = self.counts.get("depth_implausible", 0) + 1
                self.counts["depth_implausible_m"] = round(self.counts.get("depth_implausible_m", 0.0) + implausible, 3)
                if self.counts["depth_implausible"] <= 20 or self.counts["depth_implausible"] % 20 == 0:
                    self.event("depth_implausible", t_sim=round(sim_t, 2), leg_m=round(delta, 3), correction_m=round(implausible, 3),
                               still=still_now, n=self.counts["depth_implausible"])
            elif m is not None and m["ok"]:
                o.x += m["dx"]; o.y += m["dy"]
                if not slow:
                    self._ver += delta
                corr = math.hypot(m["dx"], m["dy"])
                self.counts["depth_corrections"] = self.counts.get("depth_corrections", 0) + 1
                if corr > 0.5 * delta + 0.05:
                    self._slip += delta
                    self.counts["slip_events"] = self.counts.get("slip_events", 0) + 1
                    self.event("slip", t_sim=round(sim_t, 2), leg_m=round(delta, 3), corrected_m=round(corr, 3))
            elif getattr(self, "_guard_blocked", False) and delta > 0:     # legs stepping while the depth guard sees contact range
                self._slip += delta
                self.counts["slip_unverified"] = self.counts.get("slip_unverified", 0) + 1
            else:
                if not slow:
                    self._unver += delta
                k = "depth_skipped_turning" if (m or {}).get("skipped") else ("depth_rejected" if m else "depth_no_points")
                self.counts[k] = self.counts.get(k, 0) + 1
            # linear in the leg distance since the last accepted anchor (go2_a13 vs truth after the run: error <= 0.08 m +
            # 0.18 m per metre in 95 % of samples, depth-confirmed or not); slips add sigma_slip_frac per metre on top
            moved = self._ver + self._unver + self._slow
            o.ext_var = (self._s0 + self.sigma_per_m * moved + self.sigma_slip_frac * self._slip) ** 2
        except Exception as e:
            self.event("depth_odometry_error", error=f"{type(e).__name__}: {e}"[:200])

    def _lidar_tick(self, t: float) -> None:
        """L1 scan-to-map re-anchoring (continuous while walking): buffer scans as world points through the estimate at fetch
        time; once a second match the last ~0.4 s of scans taken at nearly the current heading against static structure, after
        dropping points near perceived people. Separate worker thread, so SAM 3 checks do not delay it."""
        b = self.body
        if getattr(b, "lidar", None) is None:
            return
        o = b.odom
        if getattr(self, "_lidar_matcher", None) is None:
            from crossbot.sensors.static_map_match import StaticMapMatcher
            # lidar: low wall/counter/table bases are visible (z from 0.08 m), residual up to one map cell (0.05 m)
            self._lidar_matcher = StaticMapMatcher(REPO / "envs" / "coffee_lab" / "maps" / "coffee_lab.yaml", z_band=(0.08, 1.5),
                                                   min_inliers=200, max_resid_m=0.055)
        got = b.lidar_world()
        if got is not None:
            pts, n_scans, rng = got
            far = rng > self.lidar_min_range_m                       # go2_a17: median range 0.40 m = returns from the robot's own body
            self.lidar_buf.append((t, o.yaw, pts[far])); self.lidar_buf = [x for x in self.lidar_buf if t - x[0] <= max(self.lidar_still_s, self.recover_still_s) + 0.5]
            loc = getattr(b, "lidar_local", None)                    # gravity-levelled base frame, all ranges (own body removed by box)
            if loc is not None:
                self.lidar_live.append((t, loc)); self.lidar_live = [x for x in self.lidar_live if t - x[0] <= 1.5]
            self.counts["lidar_scans"] = self.counts.get("lidar_scans", 0) + n_scans
            if not self._lidar_logged and len(pts):
                self._lidar_logged = True
                self.event("lidar_first_scans", scans=n_scans, points=int(len(pts)), range_min=round(float(rng.min()), 3),
                           range_med=round(float(np.median(rng)), 3), range_max=round(float(rng.max()), 3),
                           z_world_p10_p90=[round(float(v), 2) for v in np.percentile(pts[:, 2], [10, 90])])
        if self.lidar_fut is not None and self.lidar_fut.done():
            try:
                r = self.lidar_fut.result(); r["source"] = "lidar"
                self._apply_walking_match(r, lag_m=self.lidar_lag_m, tag="lidar")
            except Exception as e:
                self.event("lidar_match_error", error=f"{type(e).__name__}: {e}"[:200])
            self.lidar_fut = None
        if self.lidar_still_fut is not None and self.lidar_still_fut.done():
            try:
                r = self.lidar_still_fut.result(); r["source"] = "lidar_still"
                self._apply_walking_match(r, lag_m=0.0, tag="lidar_still")
                self._lidar_still_result = dict(r.get("match") or {}, ok=bool(self._last_apply_ok), source="lidar_still", t=t)
            except Exception as e:
                self.event("lidar_match_error", error=f"{type(e).__name__}: {e}"[:200])
            self.lidar_still_fut = None
        if self._lidar_still_req and self.lidar_still_fut is None and t - self._still_since >= self.lidar_still_s + 0.3:
            # STATIONARY fix: several full L1 revolutions taken while standing still, matched as one scan
            sel = [x[2] for x in self.lidar_buf if x[0] >= self._still_since + 0.3]
            if sel:
                P_ = np.concatenate(sel, 0)
                for q in self.people_xy():
                    P_ = P_[np.linalg.norm(P_[:, :2] - np.asarray(q[:2], float)[None, :], axis=1) > 0.45]
                if getattr(self, "_lidar_matcher", None) is not None:
                    pose_xy = [o.x, o.y]; yaw0 = o.yaw; sig = self.own_sigma(); ns = len(sel)
                    if getattr(self, "_lidar_still_matcher", None) is None:      # same thresholds, its own yaw search window
                        from crossbot.sensors.static_map_match import StaticMapMatcher
                        self._lidar_still_matcher = StaticMapMatcher(REPO / "envs" / "coffee_lab" / "maps" / "coffee_lab.yaml", z_band=(0.08, 1.5),
                                                                     min_inliers=200, max_resid_m=0.055)
                    mt = self._lidar_still_matcher
                    sy = float((self.body.estimate() or {}).get("sigma_yaw_deg") or 3.0)
                    mt.yaw_w = float(min(self.still_yaw_win_max, max(3.0, 3.0 * sy)))
                    yw = mt.yaw_w
                    self.lidar_still_fut = self.lidar_pool.submit(lambda: {"match": mt.match(P_, pose_xy, sig), "pose_yaw": yaw0, "n": int(len(P_)), "batches": ns, "yaw_window_deg": yw})
                    self._lidar_still_req = False; self.last_still_fix_t = t
        if self.lidar_fut is None and t - self.last_lidar_match_t >= self.lidar_match_period and self.lidar_buf:
            sel = [x[2] for x in self.lidar_buf if t - x[0] <= 1.0 and abs(_wrap(o.yaw - x[1])) <= math.radians(3.0)]
            if sel:
                P_ = np.concatenate(sel, 0)
                for q in self.people_xy():
                    P_ = P_[np.linalg.norm(P_[:, :2] - np.asarray(q[:2], float)[None, :], axis=1) > 0.45]
                pose_xy = [o.x, o.y]; yaw0 = o.yaw; sig = self.own_sigma(); mt = self._lidar_matcher
                self.lidar_fut = self.lidar_pool.submit(lambda: {"match": mt.match(P_, pose_xy, sig), "pose_yaw": yaw0, "n": int(len(P_))})
                self.last_lidar_match_t = t

    def _apply_walking_match(self, r, lag_m=None, tag="head_depth") -> None:
        """Fuse a static-structure match from a frame taken while walking. Rejected when the heading changed more than
        walk_match_max_dyaw_deg since the frame (camera latency would turn rotation into a position error); the restarted sigma
        adds walk_match_lag_m for the lag along the path."""
        m = (r or {}).get("match")
        o = getattr(self.body, "odom", None)
        if not m or o is None:
            return
        ka, kk = f"{tag}_match_attempts", f"{tag}_match_accepted"
        self.counts[ka] = self.counts.get(ka, 0) + 1
        dyaw = abs(_wrap(o.yaw - float(r.get("pose_yaw", o.yaw))))
        ok = bool(m.get("ok")) and math.degrees(dyaw) <= self.walk_match_max_dyaw_deg
        gate = None
        if ok:                                   # jump gate: a correction beyond 2 sigma needs a second, agreeing match
            corr = np.array([m["dx"], m["dy"]], float); sig_now = self.own_sigma()
            dyaw_m = float(m.get("dyaw_deg") or 0.0)
            pend = self._jump_pending
            # F5b-2: a heading correction beyond the normal +-3 deg search (only the stationary wide search can find one) is a
            # jump too: it needs a second match agreeing within jump_agree_m and yaw_agree_deg
            if np.linalg.norm(corr) > self.jump_gate_k * sig_now or abs(dyaw_m) > self.yaw_small_deg:
                indep = pend is not None and self._independent(pend, tag, o)
                if (pend is not None and indep and self.sim_t - pend["t"] <= self.jump_confirm_s and np.linalg.norm(corr - pend["corr"]) <= self.jump_agree_m
                        and abs(dyaw_m - float(pend.get("dyaw_deg", 0.0))) <= self.yaw_agree_deg):
                    gate = f"confirmed by {pend['tag']} at t={pend['t']:.1f}"; self._jump_pending = None
                    self.counts["jump_confirmed"] = self.counts.get("jump_confirmed", 0) + 1
                else:
                    if pend is not None and not indep and np.linalg.norm(corr - pend["corr"]) <= self.jump_agree_m:
                        self.counts["jump_not_independent"] = self.counts.get("jump_not_independent", 0) + 1
                        gate = (f"held: agrees with {pend['tag']} at t={pend['t']:.1f} but not independently (same sensor family, "
                                f"viewpoint moved < {self.jump_indep_m} m and turned < {self.jump_indep_deg:.0f} deg)")
                        self._jump_pending = dict(pend, t=self.sim_t)            # keep the first viewpoint; refresh its age
                    else:
                        self._jump_pending = {"t": self.sim_t, "corr": corr, "tag": tag, "dyaw_deg": dyaw_m, "xy": (o.x, o.y), "yaw": o.yaw}
                        gate = "held: jump > 2 sigma or heading > %.0f deg, awaiting a second match" % self.yaw_small_deg
                    ok = False
                    self.counts["jump_held"] = self.counts.get("jump_held", 0) + 1
            else:
                self._jump_pending = None
        if ok:
            o.x += m["dx"]; o.y += m["dy"]
            dy_ = math.radians(float(m.get("dyaw_deg") or 0.0))
            if abs(dy_) > 1e-4 and hasattr(self.body, "rotate_yaw"):
                # F5b-2: the matcher found the heading error too (rotation about the robot); apply it, restart the yaw sigma
                # at the search step, and drop buffered scans projected with the old heading
                self.body.rotate_yaw(dy_, sigma_yaw_rad=math.radians(self.yaw_match_sigma_deg))
                self.counts["yaw_corrections"] = self.counts.get("yaw_corrections", 0) + 1
                if abs(math.degrees(dy_)) > 0.5:
                    self.lidar_buf = [x for x in self.lidar_buf if x[0] >= self.sim_t]
            s0 = float(m["sigma_xy_m"]) + (self.walk_match_lag_m if lag_m is None else lag_m)
            if tag in self.lidar_sigma_floor:          # data-sized floors (offline on go2_a18 + go2_a19, record sensorCheckA8)
                s0 = max(s0, self.lidar_sigma_floor[tag])
            jump = float(math.hypot(m["dx"], m["dy"]))
            if jump > self.unconfirmed_jump_m and not (gate or "").startswith("confirmed"):
                s0 = max(s0, self.unconfirmed_sigma_frac * jump)   # F7-7: an unconfirmed large correction is not a 0.15 m fix
                self.counts["unconfirmed_jump_sigma"] = self.counts.get("unconfirmed_jump_sigma", 0) + 1
            self._s0 = s0
            self._ver = self._unver = self._slow = self._slip = 0.0
            o.ext_var = self._s0 ** 2
            self.counts[kk] = self.counts.get(kk, 0) + 1
            self.last_anchor_t = self.sim_t
        self._last_apply_ok = ok
        if ok or gate or self.counts[ka] % 5 == 0:
            self.event("walk_match", source=tag, accepted=ok, gate=gate, head_change_deg=round(math.degrees(dyaw), 2),
                       sigma_after=round(float(self._s0), 3) if ok else None, **{k: v for k, v in m.items()})

    @staticmethod
    def _family(tag: str) -> str:
        return "lidar" if str(tag).startswith("lidar") else "camera"      # head_depth and the stationary anchor share the head camera

    def _independent(self, pend, tag, o) -> bool:
        """F7-7: a second match confirms a held jump only if it does not share the first one's ambiguity: the other sensor family,
        or the same family from a viewpoint moved >= jump_indep_m or turned >= jump_indep_deg (own estimate, robot-relative)."""
        if self._family(pend.get("tag")) != self._family(tag):
            return True
        if pend.get("xy") is None:
            return False
        moved = math.hypot(o.x - pend["xy"][0], o.y - pend["xy"][1])
        turned = abs(math.degrees(_wrap(o.yaw - float(pend.get("yaw", o.yaw)))))
        return moved >= self.jump_indep_m or turned >= self.jump_indep_deg

    def anchor_request(self, why: str) -> None:
        if getattr(self.body, "odom", None) is not None and self.anchor_fut is None:
            self._anchor_why = why; self._anchor_pending = True
        if getattr(self.body, "lidar", None) is not None:
            self._lidar_still_req, self._lidar_still_req_t, self._lidar_still_result = True, self.sim_t, None

    def anchor_busy(self) -> bool:
        return bool(self._anchor_pending or self.anchor_fut is not None or self._lidar_still_req or self.lidar_still_fut is not None)

    def anchor_result(self) -> dict:
        """Result used by the anchor stage: an accepted stationary lidar fix wins over the head-depth frame."""
        ls = self._lidar_still_result
        if ls and ls.get("ok"):
            return ls
        return getattr(self, "last_anchor_result", None) or {}

    def _anchor_tick(self, t: float) -> None:
        """Re-anchoring on static structure (crossbot.sensors.static_map_match) from one STATIONARY head depth frame with SAM 3
        person masks removed; worker thread. Accepted matches shift the estimate and restart sigma from the match quality."""
        b = self.body; o = getattr(b, "odom", None)
        if o is None:
            return
        if self.anchor_fut is not None and self.anchor_fut.done():
            try:
                r = self.anchor_fut.result()
                m = r.get("match") or {}
                self.counts["anchor_attempts"] = self.counts.get("anchor_attempts", 0) + 1
                if m.get("ok"):
                    # F7-7: the stationary head-camera anchor goes through the same jump gate and sigma rule as walking matches
                    # (e2ediag_7 637.3 s: +0.66 m accepted, sigma restarted at 0.15 m); its heading output is not applied, as before
                    self._apply_walking_match({"match": dict(m, dyaw_deg=0.0), "pose_yaw": o.yaw}, lag_m=0.0, tag="anchor")
                    if self._last_apply_ok:
                        self.counts["anchor_accepted"] = self.counts.get("anchor_accepted", 0) + 1
                    else:
                        m = dict(m, ok=False, reason="held by the jump gate (awaiting an independent match)")
                self.last_anchor_result = m
                self.event("anchor", why=self._anchor_why, sim_t_frame=r.get("sim_t"), people_masked=r.get("people_masked"), **{k: v for k, v in m.items()})
            except Exception as e:
                self.event("anchor_error", error=f"{type(e).__name__}: {e}"[:200])
            self.anchor_fut = None; self.last_anchor_t = t
        if self._anchor_pending and self.anchor_fut is None:
            if t - self._still_since >= 0.6:
                fr = self.capture()
                if fr is not None:
                    if getattr(self, "_matcher", None) is None:
                        from crossbot.sensors.static_map_match import StaticMapMatcher
                        self._matcher = StaticMapMatcher(REPO / "envs" / "coffee_lab" / "maps" / "coffee_lab.yaml")
                    sig = float(o.estimate().get("sigma_xy_m") or 0.3) if hasattr(o, "estimate") else 0.3
                    self.anchor_fut = self.submit(anchor_job, self.perc, self.body.process, self.body.K, fr, self._matcher, sig)
                    self._anchor_pending = False

    def stop(self) -> None:
        self.drive(0, 0, 0)
        self.pool.shutdown(wait=False, cancel_futures=True)
        try:
            self.watch_pool.shutdown(wait=False, cancel_futures=True)
            self.live_pool.shutdown(wait=False, cancel_futures=True)
            self.vlm_pool.shutdown(wait=False, cancel_futures=True)
            self.perc.sched.close()
        except Exception:
            pass
        try:
            self.obs.save(self.map_dir, "final")
        except Exception:
            pass
        _jdump(self.exec_dir / "controller_report.json", {"counts": self.counts, "explored_map": self.obs.summary(), "events": self.events[-2500:],
                                                          "live_perception": {"on": getattr(self, "live_on", False), "latency": getattr(self, "live_latency", []),
                                                                              "sam3": self.perc.sched.stats, "validation": self.vq.stats,
                                                                              "tracks": self.person_tracks()}})
        if getattr(self.body, "score_log", None):                   # SCORING ONLY (after-run odometry error), never read in the run
            _jdump(self.score_dir / "odometry_scoring.json", {"scoring_only": True, "samples": self.body.score_log})
        self.body.stop()

    # ---------------- helpers used by tasks ----------------
    def reset_perception_pool(self, why: str) -> None:
        """A worker call that outlived its deadline keeps its thread; start a fresh single-worker pool so later jobs do not queue
        behind it, and drop the SAM 3 connection (the next call reconnects)."""
        old = self.pool
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="go2-perception")
        try:
            old.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        self.map_fut = self.people_fut = self.anchor_fut = None
        self._anchor_pending = False
        try:                                   # a stalled worker's SAM 3 call: failed for its caller, fresh scheduler owner thread
            b_ = self.perc.reset_sam3(str(why)[:160])
            if b_:
                self.event("sam3_reset", why=str(why)[:160], abandoned=b_)
        except Exception:
            pass
        try:
            self.perc.seg = None
        except Exception:
            pass
        self.counts["perception_pool_resets"] = self.counts.get("perception_pool_resets", 0) + 1
        self.event("perception_pool_reset", why=why)

    def _trail_tick(self) -> None:
        """Breadcrumbs of the robot's own estimate (every 0.2 m) with the sigma it had there: the retrace recovery walks back
        along them (relative motion from its own odometry, no global pose needed)."""
        est = self.body.estimate() if hasattr(self.body, "estimate") else None
        if not est or est.get("x") is None:
            return
        xy = (float(est["x"]), float(est["y"]))
        if not self.trail or math.hypot(xy[0] - self.trail[-1][0], xy[1] - self.trail[-1][1]) >= 0.2:
            self.trail.append((xy[0], xy[1], float(est.get("sigma_xy_m") or 0.0), self.sim_t)); self.trail = self.trail[-80:]

    def people_down(self, t):
        if self._people_down_since is None:
            self._people_down_since = t

    def people_up(self):
        self._people_down_since = None

    def people_down_for(self, t):
        return None if self._people_down_since is None else t - self._people_down_since

    def live_check(self, vx, wz, vy=0.0):
        """Live lidar clearance (live_clearance) from the last live_window_s of own L1 scans; None without a lidar.
        A lidar that has delivered nothing for 1 s while moving counts as blocked."""
        if getattr(self.body, "lidar", None) is None:
            return None
        recent = [p_ for (tt, p_) in self.lidar_live if self.sim_t - tt <= self.live_window_s]
        if not recent:
            if self.lidar_live and self.sim_t - self.lidar_live[-1][0] > 1.0 and abs(vx) + abs(wz) > 0.02:
                return {"stop": True, "slow": False, "reason": "live lidar: no scan for > 1 s", "n": 0}
            return None
        return live_clearance(np.concatenate(recent, 0), float(vx), float(wz), final=bool(self._final_approach), vy=float(vy))

    def seat_envelope(self) -> Optional[Dict[str, Any]]:
        """Live returns inside the passing envelope that are near a mapped seat or a remembered person. Seats are risk context
        only (a person may sit there), never proof; no simulator state. Robot-relative returns keep the lidar noise only;
        the association with map-referenced seats and remembered people adds the own sigma (unknown sigma: every envelope
        return counts, fail-closed). None without a lidar or a live scan."""
        if getattr(self.body, "lidar", None) is None:
            return None
        recent = [p_ for (tt, p_) in self.lidar_live if self.sim_t - tt <= self.live_window_s]
        if not recent:
            return None
        c = GO2_LIVE_CFG
        P_ = np.asarray(np.concatenate(recent, 0), float)
        P_ = P_[np.isfinite(P_).all(1)]
        P_ = P_[(P_[:, 2] > c["z_lo"]) & (P_[:, 2] < c["z_hi"])]
        F, B, W, pad = c["front"], c["back"], c["half_w"], c["body_pad"]
        own = _own_body_mask(P_, c)
        P_ = P_[~own]
        ex = np.maximum(np.maximum(P_[:, 0] - F, -B - P_[:, 0]), 0.0); ey = np.maximum(np.abs(P_[:, 1]) - W, 0.0)
        edge = np.hypot(ex, ey)
        env_m = self.disk_m + c["noise"]
        inside = edge < env_m
        out = {"active": False, "n_envelope": int(inside.sum()), "n_risk": 0, "envelope_m": round(env_m, 3), "anchors": [],
               "ahead_m": None, "nearest_edge_m": None}
        if not inside.any():
            return out
        Q, eQ = P_[inside], edge[inside]
        sig = self.own_sigma_checked()
        if sig is None:
            risk = np.ones(len(Q), bool); out["anchors"] = ["own sigma unknown: every envelope return counts"]
        else:
            est = self.body.estimate() or {}
            o = getattr(self.body, "odom", None)
            px, py = float(est.get("x", 0.0)), float(est.get("y", 0.0))
            yaw = float(o.yaw) if o is not None and hasattr(o, "yaw") else math.radians(float(est.get("yaw_deg", 0.0)))
            cy_, sy_ = math.cos(yaw), math.sin(yaw)
            # lighter Go2 rules (Dhruv 15:58): seats are associated with their own radius + noise only (no own-sigma widening,
            # which made the zone ~1 m wide); remembered people add the own sigma capped at person_sigma_cap
            anchors = [(s_.get("id"), np.asarray(s_["pos"][:2], float), self.seat_risk_r) for s_ in (getattr(getattr(self, "prior", None), "seats", None) or [])]
            anchors += [(f"person@{q[0]:.2f},{q[1]:.2f}", np.asarray(q[:2], float), self.person_risk_r + min(sig, getattr(self, "person_sigma_cap", 0.3))) for q in self.people_xy()]
            risk = np.zeros(len(Q), bool)
            for aid, axy, r in anchors:
                d = axy - np.array([px, py]); ab = np.array([cy_ * d[0] + sy_ * d[1], -sy_ * d[0] + cy_ * d[1]])   # into the base frame
                hit = np.hypot(Q[:, 0] - ab[0], Q[:, 1] - ab[1]) < r + c["noise"]
                if hit.any():
                    risk |= hit; out["anchors"].append(aid)
        if risk.any():
            R_ = Q[risk]; eR = eQ[risk]
            ahead = (np.abs(R_[:, 1]) < W + c["corridor_pad"]) & (R_[:, 0] >= F)
            out.update(active=True, n_risk=int(risk.sum()), nearest_edge_m=round(float(eR.min()), 3),
                       ahead_m=round(float((R_[ahead, 0] - F).min()), 3) if ahead.any() else None)
            out["anchors"] = out["anchors"][:6]
        return out

    def command_kind(self, vx, vy, wz) -> str:
        """'none' | 'straight' | 'heading_correction' | 'turn'. A command is a turn (needs turn_admission) whenever it rotates
        (any nonzero |wz|) and EITHER translates slower than walk_v_min OR its turning radius v/|wz| is below
        heading_corr_radius_m: an in-place turn, or an arc tight enough to sweep like one. Only a rotation that is a small
        correction of a real straight walk (radius >= heading_corr_radius_m) is a heading correction; it keeps the walking checks."""
        v = math.hypot(float(vx), float(vy)); w = abs(float(wz))
        if w == 0.0:                                # any nonzero yaw rate is a rotation: no small-yaw pass-through
            return "straight" if v > 0.0 else "none"
        if v >= self.walk_v_min and v / w >= self.heading_corr_radius_m:
            return "heading_correction"
        return "turn"

    def _live_guard(self, vx, vy, wz):
        """Last line before the legs, for every task command (final command boundary): no translation when the walk gate fails;
        every turn (in-place or tight arc, see command_kind) only under turn_admission; the live lidar range on everything."""
        if not all(math.isfinite(v) for v in (vx, vy, wz)):
            self.counts["nonfinite_cmd_ticks"] = self.counts.get("nonfinite_cmd_ticks", 0) + 1
            return 0.0, 0.0, 0.0
        if abs(vx) + abs(vy) + abs(wz) == 0.0:
            return 0.0, 0.0, 0.0
        if self.task is None:                       # no task: nothing may move the legs (no admission bypass)
            self.counts["no_task_cmd_ticks"] = self.counts.get("no_task_cmd_ticks", 0) + 1
            if self.sim_t - getattr(self, "_notask_ev_t", -1e9) > 1.0:
                self._notask_ev_t = self.sim_t
                self.event("command_without_task_zeroed", cmd=[round(vx, 3), round(vy, 3), round(wz, 3)])
            return 0.0, 0.0, 0.0
        lc = None
        if abs(vx) + abs(vy) > 1e-6 and self.walk_gate() is not None:
            # Dhruv's 0.60 m walk gate, fail-closed (unknown / non-finite sigma counts as above it), for every task and every
            # motion source: no translation; in-place turns stay subject to the live range check below
            self.counts["sigma_hold_ticks"] = self.counts.get("sigma_hold_ticks", 0) + 1
            vx = vy = 0.0
        elif abs(vx) + abs(vy) > 1e-6 and (self.own_sigma_checked() or 0.0) > getattr(self, "slow_walk_sigma", 0.6):
            v_ = math.hypot(vx, vy)                 # lighter Go2 rules: between slow_walk_sigma and the walk limit, walk slowly
            sw_ = getattr(self, "slow_walk_speed", 0.3)
            if v_ > sw_:
                self.counts["slow_walk_ticks"] = self.counts.get("slow_walk_ticks", 0) + 1
                vx, vy = vx * sw_ / v_, vy * sw_ / v_
        kind = self.command_kind(vx, vy, wz)        # classified AFTER the walk gate: a gated mixed command is a turn, no loophole
        v_cmd = math.hypot(vx, vy)
        if kind == "turn" and v_cmd >= self.walk_v_min and abs(vy) < 1e-6:
            # lighter Go2 rules (Dhruv 15:58), r4 finding: walking arcs tighter than heading_corr_radius_m were refused as turns
            # (1502 ticks beside a standing visitor). A walking arc is widened to the heading-correction radius instead of being
            # refused; it then keeps every walking check (live clearance, envelope, passing). In-place turns still need admission.
            wz = math.copysign(v_cmd / self.heading_corr_radius_m, wz)
            kind = self.command_kind(vx, vy, wz)
            self.counts["arc_widened_ticks"] = self.counts.get("arc_widened_ticks", 0) + 1
        if kind == "turn":
            ta = self.turn_admission()
            if not ta["ok"]:
                self.counts["turn_refused_ticks"] = self.counts.get("turn_refused_ticks", 0) + 1
                if self.sim_t - getattr(self, "_turn_ev_t", -1e9) > 1.0:
                    self._turn_ev_t = self.sim_t
                    self.event("turn_refused", where="command_boundary", cmd=[round(vx, 2), round(vy, 2), round(wz, 2)], **ta)
                return 0.0, 0.0, 0.0
        if abs(vy) > 1e-6 and getattr(self.body, "lidar", None) is not None:
            v_ = math.hypot(vx, vy)                  # sideways motion: the range guard below models forward/back only, so the
            if not self.room_move_clear((vx / v_, vy / v_)):   # body box swept along the actual direction must be clear too
                self.counts["live_range_stops"] = self.counts.get("live_range_stops", 0) + 1
                if self.sim_t - self._live_ev_t > 1.0:
                    self._live_ev_t = self.sim_t
                    self.event("live_range_stop", cmd=[round(vx, 2), round(vy, 2), round(wz, 2)], reason="live return in the sideways path")
                return 0.0, 0.0, 0.0
        lc = self.live_check(vx, wz, vy)
        if lc is not None and lc["stop"]:
            self.counts["live_range_stops"] = self.counts.get("live_range_stops", 0) + 1
            if self.sim_t - self._live_ev_t > 1.0:
                self._live_ev_t = self.sim_t
                self.event("live_range_stop", cmd=[round(vx, 2), round(vy, 2), round(wz, 2)], **{k: v for k, v in lc.items() if k != "stop"})
            return 0.0, 0.0, 0.0
        se = self.seat_envelope() if abs(vx) + abs(vy) + abs(wz) > 0.0 else None
        if se is not None and se["active"]:
            # F5b-3 option B: straight at <= pass_speed or stop; never steer around inside the envelope
            why = None
            in_place = kind == "turn" and abs(vx) < 1e-6 and abs(vy) < 1e-6
            if in_place:
                # Dhruv 15:35 (option a): an in-place turn is allowed inside the envelope once turn_admission above has passed it
                # (no live return inside the 0.50 m + noise turning disk) and the live clearance found no swept contact;
                # turning while translating (arcs, heading corrections) and sideways steps stay refused
                self.counts["seat_envelope_turns"] = self.counts.get("seat_envelope_turns", 0) + 1
                if self.sim_t - getattr(self, "_seat_ev_t", -1e9) > 1.0:
                    self._seat_ev_t = self.sim_t
                    self.event("seat_envelope", stop=False, reason="in-place turn admitted by the turning check", cmd_kind=kind,
                               cmd_out=[0.0, 0.0, round(wz, 3)], **{k: v for k, v in se.items() if k != "active"})
                return 0.0, 0.0, wz
            if kind == "turn" or abs(vy) > 1e-6:
                why = "tight arc or sideways step inside the seat/person envelope"
            else:
                # lighter Go2 rules (Dhruv 15:58): <= pass_speed with heading corrections up to envelope_wz_max; a return ahead
                # only slows (the live guard's 0.30 m + noise stop ahead still applies)
                vx = float(np.clip(vx, -self.pass_speed, self.pass_speed)); wz_m = getattr(self, "envelope_wz_max", 0.3); wz = float(np.clip(wz, -wz_m, wz_m))
                lc2 = self.live_check(vx, wz)
                if lc2 is not None and lc2["stop"]:
                    why = f"straight pass blocked: {lc2['reason']}"
            self.counts["seat_envelope_ticks"] = self.counts.get("seat_envelope_ticks", 0) + 1
            if why is not None:
                self.counts["seat_envelope_stops"] = self.counts.get("seat_envelope_stops", 0) + 1
            if self.sim_t - getattr(self, "_seat_ev_t", -1e9) > 1.0:
                self._seat_ev_t = self.sim_t
                self.event("seat_envelope", stop=why is not None, reason=why, cmd_kind=kind, cmd_out=[round(vx, 3), 0.0, round(wz, 3)] if why is None else [0.0, 0.0, 0.0],
                           **{k: v for k, v in se.items() if k != "active"})
            if why is not None:
                return 0.0, 0.0, 0.0
            return vx, 0.0, wz
        if lc is not None and lc["slow"] and vx > self.pass_speed:
            self.counts["live_range_slow_ticks"] = self.counts.get("live_range_slow_ticks", 0) + 1
            vx, wz = self.pass_speed, float(np.clip(wz, -0.5, 0.5))
            if kind == "heading_correction":           # slowing must not tighten the arc into an unchecked turn
                wmax = math.hypot(vx, vy) / self.heading_corr_radius_m
                wz = float(np.clip(wz, -wmax, wmax))
        return vx, vy, wz

    def drive(self, vx, vy, wz):
        """The ONLY path from a Go2 task to the legs. The pace factor scales translation BEFORE the guard, so the guard classifies
        and checks exactly the command the legs receive (a scaled-down translation can turn a heading correction into a
        tight arc); f <= 0 holds in place."""
        f = self.speed_factor                    # pace scales translation only; turning keeps the rates the policy can track
        if f <= 0.0:                             # (scaled in-place turns stalled the Go2 at 0.27, run rv_1126_f)
            self.body.drive(0.0, 0.0, 0.0); return
        vx, vy, wz = self._live_guard(float(vx) * f, float(vy) * f, float(wz))
        if abs(vx) + abs(vy) + abs(wz) > 1e-6:
            self._still_since = self.sim_t
        self.body.drive(float(vx), float(vy), float(wz))

    def depth_guard(self) -> bool:
        raw = self.body.last_raw
        if raw is None:
            return False
        z = getattr(self.body, "last_depth_m", None) if getattr(self.body, "odometry", "sim") == "leg" else None
        if z is None:
            z = raw["truth"]                                        # clean renderer depth (fallback GO2-DEPTH, sim odometry mode)
        h, w = z.shape
        band = z[int(h * 0.35):int(h * 0.95), int(w * 0.35):int(w * 0.65)]
        n_all = band.size
        band = band[np.isfinite(band) & (band > 0.05)]
        if n_all and band.size < 0.15 * n_all:          # most of the view invalid: something inside the camera's minimum range
            self._guard_blocked = True
            return True
        self._guard_blocked = bool(band.size and np.percentile(band, 3) < self.guard_stop_m)
        return self._guard_blocked

    def capture(self):
        raw = self.body.fetch_latest()
        if raw is None:
            return None
        return {"raw": raw, "T_wc": self.body.T_wc(), "pose": self.body.pose().tolist(), "sim_t": round(self.sim_t, 3)}

    def submit(self, fn, *a):
        return self.pool.submit(fn, *a)

    def request_map_frame(self, force=False):
        self._force_map = self._force_map or force

    def _map_tick(self, t):
        if self.map_fut is not None and self.map_fut.done():
            try:
                r = self.map_fut.result(); self.obs.integrate(r["origin"], r["map_points"]); self.counts["map_frames"] += 1
            except Exception as e:
                self.event("map_error", error=f"{type(e).__name__}: {e}")
            self.map_fut = None
        busy_scan = isinstance(self.task, SurveyTask) and self.task.stage in ("scan_wait", "describe_wait")
        walking = isinstance(self.task, (NavigateTask, AdvanceTask)) or (isinstance(self.task, SurveyTask) and not busy_scan)
        if self.map_fut is None and not busy_scan and not walking and (self._force_map or t - self.last_map_t >= self.map_period):
            fr = self.capture()
            if fr is not None:
                self.map_fut = self.submit(map_job, self.body.process, self.body.K, fr); self.last_map_t = t; self._force_map = False

    def approach_handback(self, task) -> Optional[str]:
        """e2ediag_6 F6-6 (coordinator 2026-11-29: keep go2_dock, add a yield option, no rule-based trigger): between the views of a
        survey or look_around, if this robot's own head-camera sightings show a person walking toward where it stands, the
        task ends early and the turn goes back to the planner, which sees the approaching person and chooses (step to a safe
        area, keep looking, or anything else). This never moves the robot and never decides to yield. Once per task."""
        if getattr(task, "handed_back", None) or not getattr(self, "approach_handback_on", True):
            return None
        from crossbot.agents.team.core.approach import approaching
        pose = self.body.pose()
        # the raw sighting trail (every head-camera person detection of the last 12 s): nav_people keeps only the newest sighting
        # within 0.5 m, so a slow walker would leave a single point and never count as approaching (coordinator landing note)
        trail = getattr(self, "approach_trail", None) or [{"xy": p_["xy"], "t": p_["t"]} for p_ in self.nav_people]
        rows = approaching(trail, pose[:2], self.sim_t,
                           max_dist_m=self.approach_dist_m, min_closing_mps=self.approach_closing_mps)
        if not rows:
            return None
        r = rows[0]
        task.handed_back = (f"handed back to the planner (not a failure): a person is walking toward where you stand ({r['dist_m']:.1f} m away, "
                            f"closing {r['closing_mps']:.1f} m/s, {r['n']} own-camera sightings); views so far are kept")
        self.counts["approach_handbacks"] = self.counts.get("approach_handbacks", 0) + 1
        self.event("approach_handback", task=type(task).__name__, views_done=int(getattr(task, "vi", 0)), **r)
        return task.handed_back

    def people_xy(self):
        """People this controller perceived (latest survey + recent walk sightings): obstacles for planning. Not identities.
        A walking person leaves one sighting per second; e2ediag_2b: a guest walking past turned those 30 s of sightings
        into a wall around the Go2 and every view became 'no path'. A sighting older than 2 s is dropped when a NEWER sighting
        lies within the distance a person could have walked since (1.2 m/s, at most 3 m): it is most likely the same person,
        now elsewhere. Seated people keep their newest sighting."""
        rec = sorted((p_ for p_ in self.nav_people if self.sim_t - p_["t"] <= 30.0), key=lambda p_: -p_["t"])
        kept = []
        for p_ in rec:
            age = self.sim_t - p_["t"]
            if age > 2.0 and any(np.linalg.norm(np.asarray(p_["xy"][:2], float) - np.asarray(q["xy"][:2], float)) <= min(3.0, 1.2 * (q["t"] - p_["t"]) + 0.3)
                                 for q in kept):
                continue
            kept.append(p_)
        return list(self.last_people) + [p_["xy"] for p_ in kept]

    def person_observations(self, max_age_s: float = 120.0, max_n: int = 60) -> List[Dict[str, Any]]:
        """Anonymous person sightings of the last max_age_s from this robot's own head camera (SAM 3 person mask + aligned
        depth; not VLM-confirmed, no identity), one per 0.5 m cell (newest), newest first, with the simulation time of the frame.
        A walking person leaves a trail of cells, a seated one a single cell seen for longer (first_seen_age_s). Published in
        ready.json; the team runtime stores each sighting once as a sees_person fact (E4 contract: any robot may publish)."""
        rec = sorted((p_ for p_ in self.nav_people if self.sim_t - p_["t"] <= max_age_s), key=lambda p_: -p_["t"])[:max_n]
        sig = self.own_sigma()
        return [{"xy": [round(float(p_["xy"][0]), 2), round(float(p_["xy"][1]), 2)], "std_m": round(0.25 + sig, 2),
                 "t_sim": round(float(p_["t"]), 2), "age_s": round(self.sim_t - p_["t"], 1),
                 "first_seen_age_s": round(self.sim_t - p_.get("t0", p_["t"]), 1),
                 "sensor": ("go2 head D435i: survey view, SAM 3 person mask + VLM point + aligned depth" if p_.get("confirmed")
                            else "go2 head D435i: SAM 3 person mask + aligned depth"), "confirmed": bool(p_.get("confirmed"))} for p_ in rec]

    def people_radius(self) -> float:
        """Planner radius around a person (two clearances, Dhruv 2026-11-26 23:48): paths may pass a person at the PASSING clearance
        (0.3 m + own pose sigma from the person's edge, person radius 0.25 m) at reduced speed; stopping, turning in place, waiting
        and safe areas keep the 0.5 m disk (+ sigma), enforced in _Nav and by the team's safety agent. Minus the map inflation."""
        sig = self._pass_sigma if getattr(self, "_pass_sigma", None) is not None else self.own_sigma()
        return max(0.1, self.pass_clear_m + 0.25 + min(sig, getattr(self, "person_sigma_cap", 0.3)) - self.prior.inflate_m)

    def person_disk_ahead(self, pts, look_m: float) -> bool:
        """True if the next look_m metres of the polyline enter a perceived person's 0.5 m disk (+ sigma)."""
        r = self.disk_m + 0.25 + min(self.own_sigma(), getattr(self, "person_sigma_cap", 0.3)); walked = 0.0
        for a_, b_ in zip(pts, pts[1:]):
            a_, b_ = np.asarray(a_, float), np.asarray(b_, float); L = float(np.linalg.norm(b_ - a_))
            for s_ in np.linspace(0.0, 1.0, max(2, int(L / 0.05))):
                q = a_ + s_ * (b_ - a_)
                if walked + s_ * L > look_m:
                    return False
                if any(np.linalg.norm(q - np.asarray(h[:2], float)) < r for h in self.people_xy()):
                    return True
            walked += L
        return False

    def own_sigma(self) -> float:
        est = self.body.estimate() if hasattr(self.body, "estimate") else None
        return float((est or {}).get("sigma_xy_m") or 0.0)

    def own_sigma_checked(self) -> Optional[float]:
        """Own planar sigma, or None when it is unknown or not finite (fail-closed callers treat None as above the gate)."""
        try:
            est = self.body.estimate() if hasattr(self.body, "estimate") else None
            s = (est or {}).get("sigma_xy_m")
            s = None if s is None else float(s)
        except Exception:
            return None
        return s if s is not None and math.isfinite(s) and s >= 0.0 else None

    def walk_gate(self) -> Optional[str]:
        """Dhruv's standing 0.60 m walk gate for EVERY translation (fail-closed): None when walking is allowed, else the reason."""
        if getattr(self.body, "odom", None) is None:      # no odometry sigma at all (e.g. the labelled F7 simulator-pose binding):
            return "no odometry sigma (simulator-pose binding or missing odometry)"   # fail-closed; F7 is never used on this job
        s = self.own_sigma_checked()
        if s is None:
            return "own position sigma is unknown or not finite"
        if s > self.sigma_walk_limit:
            return f"own sigma {s:.2f} m > walk limit {self.sigma_walk_limit:.2f} m"
        return None

    def _live_points(self):
        c = GO2_LIVE_CFG
        recent = [p_ for (tt, p_) in self.lidar_live if self.sim_t - tt <= self.live_window_s]
        if not recent:
            return None
        P_ = np.concatenate(recent, 0)
        P_ = P_[(P_[:, 2] > c["z_lo"]) & (P_[:, 2] < c["z_hi"])]
        return P_[~_own_body_mask(P_, c)] if len(P_) else P_

    def room_direction(self):
        """Unit vector (robot frame) pointing away from the nearest live return within the turning band, or None."""
        P_ = self._live_points()
        if P_ is None or not len(P_):
            return None
        d = np.hypot(P_[:, 0], P_[:, 1]); k = int(np.argmin(d))
        if d[k] < 1e-6:
            return None
        return -P_[k, :2] / d[k]

    def room_move_clear(self, u, ahead_m: float = 0.15) -> bool:
        """No live return in the body box swept ahead_m further along u (robot frame) + 0.05 m sideways."""
        c = GO2_LIVE_CFG
        P_ = self._live_points()
        if P_ is None:
            return False
        if not len(P_):
            return True
        u = np.asarray(u, float); n_ = np.array([-u[1], u[0]])
        along, across = P_[:, :2] @ u, np.abs(P_[:, :2] @ n_)
        ext = abs(u[0]) * c["front"] + abs(u[1]) * c["half_w"]; wid = abs(u[1]) * c["front"] + abs(u[0]) * c["half_w"]
        return not bool(np.any((along > 0) & (along < ext + ahead_m) & (across < wid + 0.05)))

    def turn_admission(self) -> Dict[str, Any]:
        """Clearance policy for every in-place rotation (recovery turn and sweep, look_around, advance's turn, navigator anchor
        turn), checked before the turn starts and on every control tick while it turns. Two disks (Dhruv's decision
        2026-11-28, relayed by the coordinator):
          * live L1 returns: the robot's own lidar in its gravity-levelled base frame, scans no older than live_window_s,
            finite, height band, own body removed. These ranges are measured from the robot itself and do not depend on its
            map pose, so their disk is the 0.50 m stopping/turning disk (at least the swept body radius + pad) plus lidar range
            noise, WITHOUT the global map-pose sigma;
          * remembered people (people_xy: map-frame positions from earlier camera frames, radius 0.25 m + 0.25 m position
            std) keep that disk plus the robot's own full sigma, as before.
        Map obstacles are not part of turn admission (before and after this change); wherever they are used (planner
        inflation, people radius, navigation) they keep their sigma. No rotation when the live evidence is insufficient: no
        lidar, no scan within live_window_s, fewer than turn_min_returns finite returns, own sigma unknown / not finite (incl.
        no odometry; the person disk needs it), or people perception failing. The 0.60 m walk gate is separate and unchanged
        (rotation in place is not a walk). A stationary scan needs no admission."""
        c = GO2_LIVE_CFG
        out = {"ok": False, "reason": None}
        if getattr(self.body, "lidar", None) is None:
            out["reason"] = "no live lidar"; return out
        s = self.own_sigma_checked() if getattr(self.body, "odom", None) is not None else None
        if s is None:
            out["reason"] = "own sigma unknown / not finite or no odometry: full uncertainty not known"; return out
        recent = [p_ for (tt, p_) in self.lidar_live if self.sim_t - tt <= self.live_window_s]
        if not recent:
            out["reason"] = f"no live lidar scan in the last {self.live_window_s:.2f} s"; return out
        P_ = np.concatenate(recent, 0)
        P_ = P_[np.all(np.isfinite(P_), axis=1)] if len(P_) else P_        # a non-finite return is not a measurement
        P_ = P_[(P_[:, 2] > c["z_lo"]) & (P_[:, 2] < c["z_hi"])]
        P_ = P_[~_own_body_mask(P_, c)] if len(P_) else P_
        out["n_returns"] = int(len(P_))
        if len(P_) < self.turn_min_returns:
            out["reason"] = f"too few live lidar returns ({len(P_)} < {self.turn_min_returns})"; return out
        # lighter Go2 rules (Dhruv 2026-11-28 15:58): live returns (furniture, walls, anything the lidar sees) only need the swept
        # body circle plus lidar noise; remembered people keep the 0.50 m disk + noise + own sigma (capped at person_sigma_cap)
        disk_live = math.hypot(max(c["front"], c["back"]), c["half_w"]) + c["noise"]
        disk = max(self.disk_m, disk_live) + c["noise"] + min(s, getattr(self, "person_sigma_cap", 0.3))
        d = np.sort(np.hypot(P_[:, 0], P_[:, 1])); k = int(c["min_pts"])
        near = float(d[min(k, len(d)) - 1])
        out.update(disk_m=round(disk, 3), disk_live_m=round(disk_live, 3), sigma_m=round(s, 3), nearest_return_m=round(near, 3),
                   live_frame="robot base (L1, gravity-levelled)", live_sigma_applied=False)
        if near < disk_live:
            out["reason"] = (f"live lidar return {near:.2f} m from the centre inside the {disk_live:.2f} m turning disk "
                             f"(swept body + noise; robot-relative, no map sigma)"); return out
        down = self.people_down_for(self.sim_t)
        if down is not None:
            out["reason"] = f"people perception failing for {down:.1f} s: person disks cannot be kept"; return out
        p = self.body.pose()[:2]
        dp = min([float(np.linalg.norm(np.asarray(q[:2], float) - p)) - 0.25 - 0.25 for q in self.people_xy()] or [float("inf")])
        out["nearest_person_edge_m"] = None if not math.isfinite(dp) else round(dp, 3)
        if dp < disk:
            out["reason"] = f"perceived person {dp:.2f} m (edge, incl. 0.25 m std) inside the {disk:.2f} m turning disk (0.50 + noise + own sigma {min(s, getattr(self, 'person_sigma_cap', 0.3)):.2f})"; return out
        out["ok"] = True
        return out

    def nearest_person(self, xy):
        """(distance from the robot centre to the nearest perceived person's edge, unit vector robot -> person) or (inf, None)."""
        best = (float("inf"), None)
        for q in self.people_xy():
            v = np.asarray(q[:2], float) - np.asarray(xy[:2], float); d = float(np.linalg.norm(v)) - 0.25
            if d < best[0]:
                best = (d, v / max(1e-6, float(np.linalg.norm(v))))
        return best

    def path_blocked(self, pts, since=None):
        """First point of the polyline (robot -> waypoints) inside a blocked cell (map, observed obstacles, people), or None.
        since: the blocked mask the path was planned on. Only cells blocked NOW that were free THEN count (something new
        in the way: a person stepped in, an obstacle was observed, disks grew with sigma). e2ediag_4 F4-2: checked against the
        full mask, the polyline's 0.05 m samples hit cells that A* (start snapped to the nearest free cell, cell-line
        smoothing) had accepted, so the same path was re-planned every 2 s and the robot never moved (31-34 replans, 0 m)."""
        B = self.planner.blocked(self.people_xy(), self.people_radius())
        for a_, b_ in zip(pts, pts[1:]):
            n = max(2, int(np.linalg.norm(np.asarray(b_) - np.asarray(a_)) / 0.05))
            for s_ in np.linspace(0.0, 1.0, n)[1:]:
                q = np.asarray(a_) + s_ * (np.asarray(b_) - np.asarray(a_))
                if np.linalg.norm(q - np.asarray(pts[0])) < 0.35 or np.linalg.norm(q - np.asarray(pts[-1])) < 0.35:
                    continue                                           # own cell / goal cell may touch an inflated obstacle
                rc = self.prior.rc(float(q[0]), float(q[1]))
                if self.prior.inb(*rc) and B[rc] and (since is None or not since[rc]):
                    return q
        return None

    def _people_tick(self, t):
        """During walks: SAM 3 person check on the head camera about once a second (worker thread); also feeds the observed map.
        The scan-time watch (perceptionGaps 2) has its own future and bookkeeping (_watch_tick): it never occupies people_fut,
        so it cannot delay or replace a walking check, and it never touches the people-perception watchdog."""
        self._watch_tick(t)
        if self.people_fut is not None and self.people_fut.done():
            try:
                r = self.people_fut.result()
                self._apply_walking_match(r)
                self.obs.integrate(r["origin"], r["map_points"]); self.counts["map_frames"] += 1
                self._note_people([p_["xy"] for p_ in r.get("people", [])], float(r["sim_t"]))
                if not r.get("error") and not r.get("skipped"):
                    self._live_ingest(r, "person_check")      # livePerception: the safety check's frame feeds the tracker too
                if r.get("people"):
                    self.event("people_seen", sim_t_frame=r["sim_t"], people=_no_crop(r["people"]))
                if r.get("error"):
                    self.event("people_error", error=r["error"][:200]); self.people_down(float(r.get("sim_t") or t))
                else:
                    self.people_up()
            except Exception as e:
                self.event("people_error", error=f"{type(e).__name__}: {e}"[:200]); self.people_down(t)
            self.people_fut = None
        self._people_submit(t)

    def _watch_tick(self, t) -> None:
        """Scan-time person check: result handling, stall abandonment, submission. Counted only; never people_up/people_down."""
        wf = getattr(self, "watch_fut", None)
        if wf is not None and not wf.done() and time.time() - float(getattr(self, "watch_fut_t", time.time())) > self.scan_watch_stall_s:
            # outlived every SAM 3 deadline of a non-blocking check (connect 15 s + call 25 s): abandon it with its worker. If that
            # worker still holds the SAM 3 lock, the next caller gets a fresh lock (its own call releases only the old one)
            self.counts["scan_watch_abandoned"] = self.counts.get("scan_watch_abandoned", 0) + 1
            held = False
            try:                                       # its SAM 3 call still in flight: fail it, fresh owner thread for the next caller
                inf_ = self.perc.sched.in_flight()
                if inf_ and inf_.get("kind") == "live":
                    held = bool(self.perc.reset_sam3("scan-time check abandoned"))
            except Exception:
                pass
            self.event("scan_watch_abandoned", after_s=round(time.time() - float(self.watch_fut_t), 1), sam3_lock_reset=bool(held))
            self.watch_fut = None
            old_w = self.watch_pool
            self.watch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="go2-scan-watch")
            try:
                old_w.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            wf = None
        if wf is not None and wf.done():
            try:
                r = wf.result()
                if r.get("skipped"):                       # SAM 3 busy with a scan: skipped (nothing measured), not a failure
                    self.counts["scan_watch_skipped"] = self.counts.get("scan_watch_skipped", 0) + 1
                elif r.get("error"):
                    self.counts["scan_watch_errors"] = self.counts.get("scan_watch_errors", 0) + 1
                    self.event("scan_watch_error", error=str(r["error"])[:200])
                else:
                    self.obs.integrate(r["origin"], r["map_points"]); self.counts["map_frames"] += 1
                    self._note_people([p_["xy"] for p_ in r.get("people", [])], float(r["sim_t"]))
                    self.counts["scan_watch_checks"] = self.counts.get("scan_watch_checks", 0) + 1
                    if r.get("people"):
                        self.event("people_seen", sim_t_frame=r["sim_t"], people=_no_crop(r["people"]), during="scan")
            except Exception as e:                         # a raised watch worker: counted only, watchdog untouched
                self.counts["scan_watch_errors"] = self.counts.get("scan_watch_errors", 0) + 1
                self.event("scan_watch_error", error=f"{type(e).__name__}: {e}"[:200])
            self.watch_fut = None
        busy_scan = isinstance(self.task, SurveyTask) and self.task.stage in ("scan_wait", "describe_wait")
        if (busy_scan and self.scan_watch_s and not getattr(self, "live_on", False) and getattr(self, "watch_fut", None) is None
                and t - float(getattr(self, "last_watch_t", -1e9)) >= self.scan_watch_s):
            fr = self.capture()
            if fr is not None:
                self.watch_fut = self.watch_pool.submit(_scan_watch_job, self.perc, self.body.process, self.body.K, fr)
                self.watch_fut_t, self.last_watch_t = time.time(), t


    # ---------------- livePerception: camera agent, tracker, Cosmos validation ----------------
    def _live_tick(self, t) -> None:
        """Control-step side of the camera agent: drain a finished frame, start the next one (latest frame), collect Cosmos
        answers. Constant time, never waits; the work runs on the camera-agent and validation workers."""
        if not getattr(self, "live_on", False) or not self.body.ensure_bound():
            return
        lf = self.live_fut
        if lf is not None and not lf.done() and time.time() - self.live_fut_t > self.scan_watch_stall_s:
            self.counts["live_abandoned"] = self.counts.get("live_abandoned", 0) + 1
            reset_ = None
            try:
                inf_ = self.perc.sched.in_flight()
                if inf_ and inf_.get("kind") == "live":
                    reset_ = self.perc.reset_sam3("camera-agent frame abandoned")
            except Exception:
                pass
            self.event("live_abandoned", after_s=round(time.time() - self.live_fut_t, 1), sam3_reset=bool(reset_))
            old_ = self.live_pool
            self.live_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="go2-camera-agent")
            try:
                old_.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            self.live_fut = lf = None
        if lf is not None and lf.done():
            self.live_fut = None
            try:
                r = lf.result()
                if r.get("skipped"):
                    self.counts["live_superseded"] = self.counts.get("live_superseded", 0) + 1
                elif r.get("error"):                      # counted only: the people watchdog belongs to the safety checks
                    self.counts["live_errors"] = self.counts.get("live_errors", 0) + 1
                    if self.counts["live_errors"] in (1, 10, 100):
                        self.event("live_error", error=str(r["error"])[:200], n=self.counts["live_errors"])
                else:
                    self.counts["live_frames"] = self.counts.get("live_frames", 0) + 1
                    self._note_people([p_["xy"] for p_ in r.get("people", [])], float(r["sim_t"]))
                    self._live_ingest(r, "camera_agent")
                    if r.get("people"):
                        self.event("people_seen", sim_t_frame=r["sim_t"], people=_no_crop(r["people"]), during="camera_agent")
            except Exception as e:
                self.counts["live_errors"] = self.counts.get("live_errors", 0) + 1
                self.event("live_error", error=f"{type(e).__name__}: {e}"[:200])
        if (self.live_fut is None and t - self.last_live_t >= self.live_period_s and t - self.last_frame_t >= 0.9 * self.live_period_s
                and not self._scan_sam_due()):
            fr = self.capture()
            if fr is not None:
                self.live_fut = self.live_pool.submit(_live_job, self.perc, self.body.process, self.body.K, fr)
                self.live_fut_t, self.last_live_t = time.time(), t
        for tid, res, fsim in self.vq.pump():
            if self.tracker.apply_validation(tid, res, fsim):
                self.ready_now = True
                self.event("person_validated", track=tid, frame_sim_t=fsim, **{k: res.get(k) for k in ("state", "posture", "appearance", "wall_s", "why")})
        for gone in self.tracker.prune(t):
            (getattr(self, "live_crops", None) or {}).pop(gone, None)

    def _live_ingest(self, r, source: str, scan: Optional[dict] = None) -> None:
        """One frame's persons (camera agent, safety check or scan view) into the tracker; new or changed tracks go to the
        Cosmos validation queue (bounded, latest crop wins) and make the host publish at once."""
        if not getattr(self, "live_on", False):
            return
        fs = float(r.get("sim_t") or self.sim_t)
        self.last_frame_t = max(self.last_frame_t, fs)
        dets = [{k: v for k, v in p_.items() if k != "_crop"} for p_ in r.get("people", [])]
        n0 = self.tracker.n
        changed = self.tracker.update(dets, fs, source)
        crops = getattr(self, "live_crops", None)
        if crops is None:
            crops = self.live_crops = {}
        for p_, tid in zip(r.get("people", []), self.tracker.last_ids):
            if p_.get("_crop") is not None:
                crops[tid] = p_["_crop"]
            if p_.get("vlm_confirmed"):                   # a scan view's Cosmos point inside the mask: confirmed by the scan
                self.tracker.apply_validation(tid, {"state": "confirmed", "posture": p_.get("vlm_posture"), "appearance": p_.get("appearance"),
                                                    "model": f"{self.perc.vlm} pointing (survey scan)", "why": "VLM point inside the SAM 3 mask"}, fs)
        for tid in changed:
            tr = self.tracker.tracks.get(tid) or {}
            st = (tr.get("validation") or {}).get("state")
            new = int(tid.rsplit("-", 1)[1]) > n0
            if new:
                self.live_latency.append({"track": tid, "frame_sim_t": fs, "drained_sim_t": round(self.sim_t, 3), "wall": round(time.time(), 3),
                                          "source": source})
                self.live_latency = self.live_latency[-400:]
            if st != "confirmed" or new:
                self.vq.want(tid, crops.get(tid), fs, "new track" if new else f"changed ({tr.get('motion')}, {tr.get('posture')})", force=new)
        if changed:
            self.ready_now = True

    def _scan_sam_due(self) -> bool:
        """A survey / look_around view is settling or its SAM 3 call has not finished: the camera agent makes no SAM 3 call of its
        own (the view is itself a camera frame for the tracker), so scans never wait behind a live check."""
        tk = self.task
        if not isinstance(tk, SurveyTask):
            return False
        if tk.stage == "settle":
            return True
        if tk.stage == "scan_wait":
            return float(self.perc.done_t.get("scan", 0.0)) < float(getattr(tk, "fut_t", 0.0) or 0.0)
        return False

    def _track_annotate(self, row) -> Dict[str, Any]:
        sig_c = self.own_sigma_checked()
        pos_std = 0.25 + float(self.own_sigma())
        table, tsrc, seat, sd = assign_table(row["xy"], self.prior, self.obs_tables, pos_std, sig_c, self.sigma_walk_limit)
        return {"std": round(pos_std, 3), "table": table, "table_source": tsrc, "nearest_seat": seat["id"] if sd < 1.0 else None,
                "seat_dist_m": round(float(sd), 3), "observer": ROBOT,
                "sensor": "go2 head D435i: SAM 3 person mask + aligned depth (camera agent / person checks / survey scans), Cosmos validation"}

    def person_tracks(self) -> List[Dict[str, Any]]:
        return self.tracker.publish(self._track_annotate) if getattr(self, "live_on", False) else []

    def _note_tables(self, sc) -> None:
        """Tables a scan view measured (SAM 3 + depth) for the live table assignment: newest per mapped table."""
        for tb in sc.get("tables", []) or []:
            if "xy" not in tb or not tb.get("mapped_id"):
                continue
            self.obs_tables = [o for o in self.obs_tables if o["mapped_id"] != tb["mapped_id"]] + [{"xy": np.asarray(tb["xy"], float), "mapped_id": tb["mapped_id"]}]

    def _note_people(self, xys, sim_t: float, source: str = "people_check", confirmed: bool = False) -> None:
        """Person floor positions from this robot's own head camera at frame time sim_t: navigation obstacles (nav_people keeps
        the newest sighting per 0.5 m; published as person_observations) and the raw approach trail (every detection, 12 s)."""
        trail_ = getattr(self, "approach_trail", None)
        if trail_ is None:
            trail_ = self.approach_trail = []
        for xy in xys:                                  # raw trail for approach_handback (F6-6 landing note 1)
            trail_.append({"xy": [float(xy[0]), float(xy[1])], "t": float(sim_t)})
        self.approach_trail = [q for q in trail_ if float(sim_t) - q["t"] <= 12.0][-200:]
        for xy in xys:
            xy = [float(xy[0]), float(xy[1])]
            near_ = [q for q in self.nav_people if np.linalg.norm(np.asarray(q["xy"]) - np.asarray(xy)) <= 0.5]
            if any(q["t"] > sim_t for q in near_):     # a newer sighting of this spot already exists (a scan frame is older than a check)
                continue
            t0_ = min([q.get("t0", q["t"]) for q in near_ if sim_t - q["t"] <= 6.0] or [sim_t])
            self.nav_people = [q for q in self.nav_people if np.linalg.norm(np.asarray(q["xy"]) - np.asarray(xy)) > 0.5]
            self.nav_people.append({"xy": xy, "t": sim_t, "t0": t0_, **({"confirmed": True} if confirmed else {})})
        if xys and source == "scan":
            self.counts["scan_people_noted"] = self.counts.get("scan_people_noted", 0) + len(xys)
            self.ready_now = True                       # publish this view's sightings with the next host tick (perceptionGaps 3)

    def _people_submit(self, t) -> None:
        busy_scan = isinstance(self.task, SurveyTask) and self.task.stage in ("scan_wait", "describe_wait")
        walking = isinstance(self.task, (NavigateTask, AdvanceTask)) or (isinstance(self.task, SurveyTask) and not busy_scan)
        # idle watch (e2ediag_2b: a seated guest was in the Go2's own head camera from sim 62 s to 958 s while it stood idle, and
        # nothing recorded her): with no task the same person check runs every 2 s, so the robot keeps observing and publishes
        # anonymous sightings (person_observations in ready.json) for every team's memory.
        idle = self.task is None and self.active is None
        period = 1.0 if walking else (self.idle_watch_s if idle else None)
        if period is not None and self.people_fut is None and self.map_fut is None and t - self.last_people_t >= period:
            fr = self.capture()
            if fr is not None:
                mt = None
                if getattr(self.body, "odom", None) is not None:
                    if getattr(self, "_matcher", None) is None:
                        from crossbot.sensors.static_map_match import StaticMapMatcher
                        self._matcher = StaticMapMatcher(REPO / "envs" / "coffee_lab" / "maps" / "coffee_lab.yaml")
                    mt = self._matcher
                self.people_fut = self.submit(people_job, self.perc, self.body.process, self.body.K, fr, mt, self.own_sigma()); self.last_people_t = t

    def inputs(self) -> Dict[str, Any]:
        return {"observed": ["go2 head D435i RGB-D (SAM 3 masks, %s pointing, aligned depth)" % self.perc.vlm, "observed occupancy map (head depth)"],
                "layout_prior": [self.prior.source + ": navigation map, region boxes, seat/table ids, docks"],
                "pose": [POSE_SOURCE if self.body_pose_is_sim() else POSE_SOURCE_LEG],
                "simulator": [POSE_SOURCE] if self.body_pose_is_sim() else [], "not_used": ["layout people", "seat occupied_by", "scenario ids", "customer registry (team-owned)"]}

    def score(self, seq, persons, tables):
        """Scoring only (never in the result): nearest simulator person prim to each perceived person."""
        try:
            truth = self.body.truth_people() or {}
            rows = []
            for p_ in persons:
                xy = np.array(p_["position"][:2])
                if truth:
                    k = min(truth, key=lambda k: float(np.linalg.norm(np.array(truth[k][:2]) - xy)))
                    rows.append({"position": p_["position"], "table": p_["table"], "truth_prim": k, "truth_xy": _r(truth[k][:2]),
                                 "error_m": round(float(np.linalg.norm(np.array(truth[k][:2]) - xy)), 3)})
            _jdump(self.score_dir / f"{seq}.json", {"scoring_only": True, "persons": rows, "truth_people": truth, "tables_observed": tables,
                                                    "sim_t": round(self.sim_t, 3)})
        except Exception as e:
            self.event("score_error", error=f"{type(e).__name__}: {e}")

    def result(self, ok, reason, facts, measured, evidence, extra_fb=()):
        self.drive(0, 0, 0)
        if isinstance(self.task, SurveyTask) and ok:
            self.last_people = [p_["position"][:2] for p_ in measured.get("persons", [])]
        fbs = ([F7] if self.body_pose_is_sim() else [LDOCK]) + [L1] + ([GO2OBS] if getattr(self.body, "policy_obs", "sim") == "sim" else []) + list(extra_fb)
        if not self.perc.require_vlm:
            fbs.append({"id": "V0", "where": "go2 cafe perception", "why": "require_vlm off: SAM 3 score >= 0.5 accepted without a VLM point"})
        res = {"success": bool(ok), "failure_reason": reason, "facts": facts, "measured": measured, "evidence": [str(e) for e in evidence],
               "fallbacks": fbs, "executor": EXECUTOR, "backend": "live:cafe_host"}
        self.event("task_done", seq=(self.active or {}).get("seq"), success=bool(ok), reason=reason)
        self.active, self.task = None, None
        return res

    def event(self, kind, **kw):
        self.events.append({"kind": kind, "sim_t": round(self.sim_t, 3), "wall": round(time.time(), 2), **kw})


# ============================================================================================ Kit body (Isaac only)
class StillYawBias:
    """Yaw gyro bias and stillness from the Go2's OWN sensors (e2ediag_5b F5b-2: the integrated heading drifted 0.064 deg/s
    while the robot stood still, 57 deg in 740 s, and the leg distance crept 1 mm/s from stance jitter). A 1 s window passes
    when the command has been zero for >= 2 s, every leg joint speed stays below qd_max (encoders: nothing moves), the mean
    |accel| is within 0.3 m/s^2 of g and the yaw-rate spread is small; then the body cannot be turning, so the mean yaw rate
    is the bias (first window sets it, later ones blend 0.3). Only the yaw bias is estimated; it is subtracted from the gyro
    fed to the odometry (the locomotion policy keeps the raw reading). verified(t): a window passed within the last 1.5 s
    and no command since. Pure stillness logic, no simulator state."""

    def __init__(self, window_s: float = 1.0, quiet_s: float = 2.0, qd_max: float = 0.15, wz_std_max: float = 0.02,
                 jump_max: float = 0.05, bias_max: float = 0.02):
        # bias_max: a yaw rate above 0.02 rad/s (1.1 deg/s) with quiet encoders is a slide or a push, never a gyro bias
        self.window_s, self.quiet_s, self.qd_max, self.wz_std_max, self.jump_max, self.bias_max = window_s, quiet_s, qd_max, wz_std_max, jump_max, bias_max
        self.W: List[tuple] = []
        self.bias_z, self.bias_set, self.n_windows = 0.0, False, 0
        self.last_cmd_t, self.last_pass_t, self.records = -1e9, -1e9, []

    def update(self, t: float, cmd, qd, gyro, accel) -> Optional[dict]:
        if cmd is not None and float(np.abs(np.asarray(cmd, float)).sum()) > 1e-6:
            self.last_cmd_t, self.W = t, []
            return None
        qd_ = float(np.max(np.abs(np.asarray(qd, float)))) if len(qd) else 0.0
        if qd_ > self.qd_max or not np.all(np.isfinite(gyro)) or not np.all(np.isfinite(accel)):
            self.W = []
            return None
        self.W.append((t, float(gyro[2]), float(np.linalg.norm(accel))))
        if t - self.last_cmd_t < self.quiet_s or self.W[-1][0] - self.W[0][0] < self.window_s:
            return None
        A = np.array(self.W); self.W = []
        wz, an = A[:, 1], A[:, 2]
        if abs(float(an.mean()) - 9.81) > 0.3 or float(wz.std()) > self.wz_std_max:
            return None
        mz = float(wz.mean())
        if abs(mz) > self.bias_max:
            return None
        if self.bias_set and abs(mz - self.bias_z) > self.jump_max:      # a real turn or a disturbance, not a bias change
            return None
        self.bias_z = mz if not self.bias_set else 0.7 * self.bias_z + 0.3 * mz
        self.bias_set, self.last_pass_t = True, t
        self.n_windows += 1
        rec = {"t": round(t, 3), "mean_wz": round(mz, 6), "bias_z": round(self.bias_z, 6), "n": int(len(A))}
        if self.n_windows <= 3 or self.n_windows % 50 == 0:
            self.records.append(rec)
        return rec

    def verified(self, t: float) -> bool:
        return self.bias_set and t - self.last_pass_t <= 1.5 and self.last_pass_t > self.last_cmd_t


class Go2IsaacBody:
    """The coffee_lab Go2 (articulation already in the stage), its flat-ground velocity policy and the head D435i rig."""

    def __init__(self, host, root=GO2_ROOT, cam_pitch=0.0, cam_hz=15.0, ctrl_hz=50, odometry: str = "sim", policy_obs: str = "sim",
                 lidar: bool = False):
        """odometry 'leg': pose from leg-inertial odometry (joint encoders + IMU, crossbot.sensors.leg_odometry), started at the
        mapped dock pose; 'sim' (default, old behaviour): simulator base pose, fallback F7. policy_obs 'imu': the locomotion
        policy gets angular rate from the IMU, gravity from the attitude filter and base velocity from the leg odometry; 'sim'
        (default): from the simulator root state (listed as fallback GO2-OBS)."""
        if odometry not in ("sim", "leg") or policy_obs not in ("sim", "imu"):
            raise ValueError(f"odometry {odometry!r} / policy_obs {policy_obs!r}")
        if policy_obs == "imu" and odometry != "leg":
            raise ValueError("policy_obs 'imu' needs odometry 'leg' (base velocity estimate)")
        self.odometry, self.policy_obs = odometry, policy_obs
        self.use_lidar = bool(lidar) and odometry == "leg"     # L1 scan-to-map re-anchoring (leg odometry only)
        self.odom, self.imu, self.score_log, self._last_score_t = None, None, [], -1e9
        self.lidar, self.T_base_lidar = None, np.eye(4)
        self.host, self.root, self.cam_pitch, self.cam_hz = host, root, float(cam_pitch), cam_hz
        self.phys_hz = int(getattr(host, "physics_hz", 200) or 200)
        self.dec = max(1, round(self.phys_hz / ctrl_hz))
        self.o, self.steps, self.cmd, self.dead, self.fall_why = None, 0, (0.0, 0.0, 0.0), False, None
        self.last_raw, self.rig, self.stage = None, None, None
        self.err = None
        self.still = StillYawBias()          # e2ediag_5b F5b-2: yaw gyro bias from verified stillness (odometry input only)
        host.on_physics(self._on_physics)

    def setup(self, stage, world, lab_frame):
        from pxr import Usd, UsdPhysics
        for p in (str(REPO), str(REPO / "tools" / "envs")):
            if p not in sys.path:
                sys.path.insert(0, p)
        import d435i_rig as RIG
        from crossbot.sensors.specs import load_suite
        self.stage, self.RIG = stage, RIG
        p0 = stage.GetPrimAtPath(self.root)
        if not p0:
            raise RuntimeError(f"Go2 not in the stage at {self.root}")
        arts = [p for p in Usd.PrimRange(p0) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        base = [p for p in Usd.PrimRange(p0) if p.GetName() == "base" and p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if not arts or not base:
            raise RuntimeError(f"Go2 articulation/base not found under {self.root}")
        self.art_path, self.base_path = str(arts[0].GetPath()), str(base[0].GetPath())
        sen = load_suite("go2").sensors["d435"]
        p_ = self.cam_pitch
        Ry = np.array([[math.cos(p_), 0, math.sin(p_)], [0, 1, 0], [-math.sin(p_), 0, math.cos(p_)]])
        C_LINK_TO_USDCAM = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        T = np.eye(4); T[:3, 3] = np.array(sen.xyz, float); T[:3, :3] = Ry @ C_LINK_TO_USDCAM
        self.T_base_rig = T
        from pxr import Gf
        q = Gf.Matrix3d(*[float(v) for v in T[:3, :3].T.flatten()]).ExtractRotation().GetQuat()
        self.rig = RIG.D435iRig(stage, f"{self.base_path}/cafe_head_d435i", T[:3, 3], [q.GetReal(), *q.GetImaginary()], self.cam_hz, 7)
        Tc = np.eye(4); Tc[0, 3] = RIG.PROFILE["rgb_to_depth_offset_m"]
        self.T_rig_color_opt = Tc @ np.diag([1.0, -1.0, -1.0, 1.0])
        self.K = RIG.K["color"]
        self.W, self.H = RIG.W, RIG.H
        self.hfov_deg = 2 * math.degrees(math.atan(RIG.W / 2 / self.K["fx"]))
        if self.odometry == "leg":
            from crossbot.sensors.isaac_rig import attach_imu
            from crossbot.sensors.leg_odometry import GO2 as GO2_LEGS, LegInertialOdometry
            self.imu = attach_imu(stage, robot_root=self.root, sensor=load_suite("go2").sensors["imu"], seed=11)
            self.odom = LegInertialOdometry(GO2_LEGS)
            if self.use_lidar:                                       # Unitree L1 (360 deg) on the base: suite go2 sensor 'l1'
                from crossbot.sensors.isaac_rig import attach_lidar
                sen_l1 = load_suite("go2").sensors["l1"]
                self.lidar = attach_lidar(stage, robot_root=self.root, sensor=sen_l1)
                self.T_base_lidar = np.asarray(sen_l1.T_parent_sensor, float)

    def lidar_world(self):
        """L1 scans fetched since the last call, as world points through the ESTIMATED base pose at fetch time:
        (points (N, 3), n_scans, ranges (N,)). Sensor-frame ranges are kept for the sanity log."""
        if self.lidar is None or self.odom is None:
            return None
        scans = self.lidar.fetch()
        if not scans:
            return None
        P_ = np.concatenate([s.xyz for s in scans], 0).astype(float)
        rng = np.linalg.norm(P_, axis=1)
        T = np.eye(4); T[:3, :3] = self.odom.R_wb(); T[:3, 3] = [self.odom.x, self.odom.y, self.odom.z]
        Tw = T @ self.T_base_lidar
        # live range guard input, independent of the x/y estimate: base frame levelled with the IMU attitude (yaw removed),
        # z above the floor from the leg-kinematics base height
        cy_, sy_ = math.cos(self.odom.yaw), math.sin(self.odom.yaw)
        Rl = np.array([[cy_, sy_, 0.0], [-sy_, cy_, 0.0], [0.0, 0.0, 1.0]]) @ self.odom.R_wb()
        Pb = P_ @ self.T_base_lidar[:3, :3].T + self.T_base_lidar[:3, 3]
        self.lidar_local = Pb @ Rl.T + np.array([0.0, 0.0, float(self.odom.z)])
        return (P_ @ Tw[:3, :3].T + Tw[:3, 3]), len(scans), rng

    def rotate_yaw(self, dyaw_rad: float, sigma_yaw_rad: Optional[float] = None) -> None:
        """Turn the attitude estimate about the world z axis by dyaw (an accepted static-structure match measured the heading
        error); roll and pitch stay with the accelerometer correction. Optionally restart the yaw variance."""
        o = self.odom
        if o is None or not math.isfinite(float(dyaw_rad)):
            return
        from crossbot.sensors.leg_odometry import _quat_mul
        h = 0.5 * float(dyaw_rad)
        o.q_att = _quat_mul(np.array([math.cos(h), 0.0, 0.0, math.sin(h)]), o.q_att); o.q_att /= np.linalg.norm(o.q_att)
        R = o.R_wb(); o.yaw = math.atan2(R[1, 0], R[0, 0])
        if sigma_yaw_rad is not None:
            o.var_yaw = float(sigma_yaw_rad) ** 2

    def still_verified(self) -> bool:
        return self.still.verified(self.steps / self.phys_hz)

    def odom_reset(self, x, y, yaw_rad, sigma_xy=0.05):
        """Known start: the mapped dock pose (layout prior), never the simulator."""
        if self.odom is not None:
            self.odom.reset(x, y, yaw_rad, sigma_xy=sigma_xy)

    def estimate(self):
        return self.odom.estimate() if self.odom is not None else None

    hfov_deg = 87.0
    K = None

    def cameras(self):
        return [f"{self.rig.path}/color"] if self.rig is not None else []

    def find_ids(self, ids):
        from pxr import Usd
        out = {}
        for p in Usd.PrimRange(self.stage.GetPrimAtPath("/World")):
            v = p.GetCustomDataByKey("crossbot:id")
            if v in ids and v not in out:
                out[v] = str(p.GetPath())
        return out

    def ensure_bound(self) -> bool:
        if self.o is not None:
            return True
        try:
            from isaacsim.core.simulation_manager import SimulationManager
            from crossbot.robots.go2.locomotion import Go2FlatVelocityPolicy
            from crossbot.pilot import safety as SF
            view = SimulationManager.get_physics_sim_view()
            if view is None:
                return False
            art = view.create_articulation_view(self.art_path)
            if art is None or art.count != 1:
                return False
            o = type("H", (), {})()
            o.art, o.backend = art, SimulationManager.get_backend() or "numpy"
            raw_q, raw_g = art.get_dof_positions(), art.get_dof_stiffnesses()
            o.dev, o.gdev = getattr(raw_q, "device", None), getattr(raw_g, "device", None)
            if o.backend == "torch":
                import torch
                o.torch = torch; o.idx0 = torch.tensor([0], dtype=torch.int32, device=o.dev)
            else:
                o.idx0 = np.array([0], dtype=np.int32)
            dofs = list(art.shared_metatype.dof_names); links = list(art.shared_metatype.link_names)
            pol = Go2FlatVelocityPolicy()
            miss = [n for n in pol.joint_names if n not in dofs]
            if miss:
                raise RuntimeError(f"Go2 USD lacks policy joints {miss}")
            o.idx = np.array([dofs.index(n) for n in pol.joint_names]); o.base_idx = links.index("base")
            kp, kd = self._np(art.get_dof_stiffnesses()), self._np(art.get_dof_dampings())
            kp[0, o.idx] = 0.0; kd[0, o.idx] = 0.0                     # DC-motor actuator model: torques from the policy PD
            art.set_dof_stiffnesses(self._ten(o, kp, True), o.idx0); art.set_dof_dampings(self._ten(o, kd, True), o.idx0)
            o.tau = np.zeros_like(self._np(raw_q)); o.pt = pol.default_joint_pos.copy()
            self.pol, self.SF, self.fall = pol, SF, SF.FallMonitor("go2", **SF.GO2_FALL)
            from crossbot.robots.g1.ik import quat_xyzw_to_matrix
            from crossbot.robots.go2.locomotion import VelocityCommand
            self.q2m, self.VC = quat_xyzw_to_matrix, VelocityCommand
            self.o = o
            return True
        except Exception:
            self.err = traceback.format_exc()[-1500:]
            return False

    @staticmethod
    def _np(x):
        return x.detach().cpu().numpy().astype(np.float64).copy() if hasattr(x, "detach") else np.array(x, dtype=np.float64, copy=True)

    def _ten(self, o, a, gain=False):
        a = np.ascontiguousarray(a, dtype=np.float32)
        return o.torch.as_tensor(a, device=o.gdev if gain else o.dev) if o.backend == "torch" else a

    def _on_physics(self, dt):
        o = self.o
        if o is None:
            return
        self.steps += 1
        art = o.art
        qq, qd = self._np(art.get_dof_positions())[0], self._np(art.get_dof_velocities())[0]   # joint encoders
        t_s = self.steps / self.phys_hz
        imu = None
        if self.odom is not None:
            imu = self.imu.read()
            load = {leg: abs(float(o.tau[0, i])) for n, i in zip(self.pol.joint_names, o.idx) for leg in (n.split("_")[0],) if n.endswith("calf_joint")}
            self.still.update(t_s, self.cmd, qd[o.idx], imu["gyro"], imu["accel"])
            g_od = np.array(imu["gyro"], float); g_od[2] -= self.still.bias_z      # odometry only; the policy keeps the raw gyro
            self.odom.update(t_s, {n: float(qq[i]) for n, i in zip(self.pol.joint_names, o.idx)}, g_od, imu["accel"],
                             leg_load=load)                     # stance from the robot's own knee-motor torque command
        if t_s - self._last_score_t >= 0.5:                           # SCORING ONLY: simulator pose next to the estimate
            tr_ = self._np(art.get_root_transforms())[0]
            self.score_log.append({"t": round(t_s, 3), "truth": [round(float(tr_[0]), 4), round(float(tr_[1]), 4),
                                   round(math.degrees(self.SF.yaw_from_quat_xyzw(tr_[3:7])), 2)], "est": self.estimate()})
            self._last_score_t = t_s
        if self.steps % self.dec == 0 and not self.dead:
            if self.policy_obs == "imu":
                Rwb = self.odom.R_wb()
                o.pt = self.pol.step(np.array(self.odom.v_body), np.asarray(imu["gyro"], float), Rwb.T @ np.array([0.0, 0.0, -1.0]),
                                     self.VC(*self.cmd), qq[o.idx], qd[o.idx])
            else:
                tr, vel = self._np(art.get_root_transforms())[0], self._np(art.get_root_velocities())[0]
                R = self.q2m(tr[3:7])
                o.pt = self.pol.step(R.T @ vel[:3], R.T @ vel[3:6], R.T @ np.array([0.0, 0.0, -1.0]), self.VC(*self.cmd), qq[o.idx], qd[o.idx])
            if self.odom is not None:
                Rwb = self.odom.R_wb()
                tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(Rwb[2, 2])))))
                fell = self.fall.check(t_s, float(getattr(self.odom, "height_kin", self.odom.z)), tilt)
            else:
                tr = self._np(art.get_root_transforms())[0]
                fell = self.fall.check(t_s, float(tr[2]), self.SF.tilt_deg_from_quat_xyzw(tr[3:7]))
            if fell:
                self.dead, self.fall_why = True, self.fall.reason
        o.tau[0, o.idx] = -2.0 * qd[o.idx] if self.dead else self.pol.pd_torque(o.pt, qq[o.idx], qd[o.idx])
        art.set_dof_actuation_forces(self._ten(o, o.tau, True), o.idx0)

    def pose(self):
        if self.odom is not None:
            return np.array([self.odom.x, self.odom.y, self.odom.yaw])
        tr = self._np(self.o.art.get_root_transforms())[0]
        return np.array([tr[0], tr[1], self.SF.yaw_from_quat_xyzw(tr[3:7])])

    def T_wc(self):
        if self.odom is not None:                                   # camera pose from the estimated base pose + static mount
            T = np.eye(4); T[:3, :3] = self.odom.R_wb(); T[:3, 3] = [self.odom.x, self.odom.y, self.odom.z]
            return T @ self.T_base_rig @ self.T_rig_color_opt
        lt = self._np(self.o.art.get_link_transforms())[0]
        T = np.eye(4); T[:3, :3] = self.q2m(lt[self.o.base_idx, 3:7]); T[:3, 3] = lt[self.o.base_idx, :3]
        return T @ self.T_base_rig @ self.T_rig_color_opt

    def fetch_latest(self):
        raw = self.rig.fetch() if self.rig is not None else None
        if raw is not None:
            self.last_raw = raw
            if self.odometry == "leg":                             # obstacle guard on the modelled D435i depth, not clean depth
                try:
                    dm = np.asarray(self.rig.process(raw)["depth_mm"], np.float32) / 1000.0
                    self.last_depth_m = np.where(dm > 0, dm, np.nan)
                except Exception:
                    self.last_depth_m = None
        return raw

    def process(self, raw):
        return self.rig.process(raw)

    def drive(self, vx, vy, wz):
        self.cmd = (vx, vy, wz)

    def fallen(self):
        return self.dead

    def fall_reason(self):
        return self.fall_why

    def truth_people(self):
        """SCORING ONLY: active prims tagged crossbot:semantic == person (layout guests and the scenario customer)."""
        from pxr import Usd, UsdGeom
        out = {}
        root = self.stage.GetPrimAtPath("/World/People")
        for p in (Usd.PrimRange(root) if root else []):
            if p.IsActive() and p.GetCustomDataByKey("crossbot:semantic") == "person":
                m = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)
                t = m.ExtractTranslation()
                out[str(p.GetCustomDataByKey("crossbot:id") or p.GetPath())] = [round(t[0], 3), round(t[1], 3)]
        return out

    def stop(self):
        self.cmd = (0.0, 0.0, 0.0)


# ============================================================================================ host binding
def go2(host, vlm: str = "cosmos", max_views: int = 5, cam_pitch: float = 0.0, cam_hz: float = 15.0,
        sam3_ports=(18742, 18741), require_vlm: bool = True, executor: str = EXECUTOR, odometry: str = "sim", policy_obs: str = "sim",
        lidar: bool = False):
    """--bind go2=go2_customer=crossbot.robots.go2.cafe_controller:go2[?kwargs] (odometry=leg for robot-centric pose)"""
    body = Go2IsaacBody(host, cam_pitch=cam_pitch, cam_hz=cam_hz, odometry=odometry, policy_obs=policy_obs, lidar=lidar)
    return Go2CafeController(body, Path(host.run_dir) / executor, perceiver=Perceiver(vlm, sam3_ports, require_vlm), max_views=max_views)


def _preflight(vlm: str = "cosmos", require_vlm: bool = True, odometry: str = "sim", **_) -> Optional[str]:
    """Kit-free: map files, rig profile, policy weights, SAM 3 key (always: walks use SAM 3 person checks, require_vlm only adds the VLM)."""
    probs = []
    if odometry == "leg":
        try:
            from crossbot.sensors.leg_odometry import GO2 as _g  # noqa: F401
            from crossbot.sensors.specs import load_suite
            load_suite("go2").sensors["imu"]
        except Exception as e:
            probs.append(f"leg odometry: {type(e).__name__}: {e}")
    try:
        MapPrior()
    except Exception as e:
        probs.append(f"layout prior: {type(e).__name__}: {e}")
    for f in ("d435i_rig.py", "d435i_profile.json"):
        if not (REPO / f).exists():
            probs.append(f"missing {f}")
    try:
        from crossbot.robots.go2 import locomotion  # noqa: F401
    except Exception as e:
        probs.append(f"go2 policy module: {type(e).__name__}: {e}")
    from crossbot.perception.sam3_client import key_available
    if not key_available():          # SAM 3 person masks are used with and without the VLM (vlm=none is SAM 3-only)
        probs.append("no SAM 3 key (SAM3_SERVER_KEY or ~/.config/crossbot/sam3_server.key)")
    if vlm not in ("cosmos", "qwen", "none"):
        probs.append(f"vlm {vlm!r} not in cosmos|qwen|none")
    if vlm == "none" and require_vlm:
        probs.append("vlm none needs require_vlm false (SAM 3-only mode, fallback V0)")
    return "; ".join(probs) or None


go2.preflight = _preflight
