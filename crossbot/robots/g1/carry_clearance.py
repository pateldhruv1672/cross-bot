"""Carrying clearance for the G1 holding a tray (Dhruv 2026-11-27 04:15, clearanceDecision/carryingTray).

Clearance is measured from the edge of the robot + tray + hands footprint, not from a disk around the pelvis:
  - furniture: >= 0.10 m walking straight at <= 0.15 m/s; people: >= 0.30 m (people are not classified here, see notes)
  - turning only where the circle swept by the footprint clears everything by 0.10 m (plus own pose sigma)
  - the target surface is exempt during the final slow approach and the placement.

Planning (offline, map prior): straight legs with the heading held; an in-place turn only at a vertex whose clearance covers
the swept circle; elsewhere the robot keeps its heading and steps holonomically, and that leg's swept footprint is checked.
Live (robot-centric): MID-360 / head-depth points in the pelvis frame against the footprint polygon; points inside the
polygon (own body, arms, tray) are dropped. No simulator state anywhere in this module.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

FURNITURE_M = 0.10
PERSON_M = 0.30
CARRY_V_MAX = 0.15


def _hull(pts):
    pts = sorted(map(tuple, np.asarray(pts, float)))
    if len(pts) < 3:
        return np.asarray(pts)
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.asarray(lo[:-1] + up[:-1])


def footprint(tray_x: float = 0.30, tray_depth: float = 0.329, tray_len: float = 0.448, hand_out: float = 0.06,
              body_half: Sequence[float] = (0.17, 0.24)) -> np.ndarray:
    """Convex footprint (pelvis frame, x forward, metres) of the standing G1 holding the tray in front: torso/shoulders
    rectangle, tray rectangle centred tray_x ahead (long side across the robot), hands hanging hand_out outside the short ends."""
    bx, by = body_half
    hx, hy = tray_depth / 2, tray_len / 2
    pts = [(-bx, -by), (-bx, by), (bx, -by), (bx, by),
           (tray_x - hx, -hy), (tray_x - hx, hy), (tray_x + hx, -hy), (tray_x + hx, hy),
           (tray_x - 0.07, -(hy + hand_out)), (tray_x + 0.07, -(hy + hand_out)), (tray_x - 0.07, hy + hand_out), (tray_x + 0.07, hy + hand_out)]
    return _hull(pts)


def swept_radius(poly: np.ndarray) -> float:
    return float(np.max(np.linalg.norm(np.asarray(poly, float), axis=1)))


def _samples(poly: np.ndarray, step: float = 0.02) -> np.ndarray:
    """Boundary (dense) and interior points of the polygon."""
    P = np.asarray(poly, float); out = []
    for a, b in zip(P, np.roll(P, -1, 0)):
        n = max(2, int(math.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    lo, hi = P.min(0), P.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], 0.05), np.arange(lo[1], hi[1], 0.05))
    G = np.stack([gx.ravel(), gy.ravel()], 1)
    return np.vstack(out + [G[inside(G, P)]])


def inside(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Points strictly inside a convex counter-clockwise polygon."""
    pts = np.asarray(pts, float); P = np.asarray(poly, float); ok = np.ones(len(pts), bool)
    for a, b in zip(P, np.roll(P, -1, 0)):
        ok &= ((b[0] - a[0]) * (pts[:, 1] - a[1]) - (b[1] - a[1]) * (pts[:, 0] - a[0])) > 0
    return ok


def placed(poly: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.asarray(poly, float) @ np.array([[c, s], [-s, c]]) + np.array([x, y])


def map_clearance(dist_fn: Callable[[np.ndarray], np.ndarray], poly: np.ndarray, x: float, y: float, yaw: float) -> float:
    """Footprint-edge clearance at a pose from a map distance function (distance to the nearest obstacle per point).
    An obstacle inside the footprint gives 0. For a target-surface exemption pass a field built without the target."""
    d = np.asarray(dist_fn(placed(_samples(poly), x, y, yaw)), float)
    return float(d.min()) if len(d) else float("inf")


def sweep_clearance(dist_fn, poly, a, b, yaw, step: float = 0.05) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(2, int(math.ceil(np.linalg.norm(b - a) / step)) + 1)
    return min(map_clearance(dist_fn, poly, *(a + (b - a) * u), yaw) for u in np.linspace(0, 1, n))


def turn_clearance(dist_fn, poly, x, y) -> float:
    """Clearance of the circle the footprint sweeps when turning in place at (x, y): map distance at the pivot minus radius."""
    return float(dist_fn(np.array([[x, y]]))[0]) - swept_radius(poly)


def simplify(path: np.ndarray, free_fn: Callable[[np.ndarray, np.ndarray], bool]) -> np.ndarray:
    """Greedy line-of-sight shortcutting on the (inflated) free grid."""
    P = np.asarray(path, float); out = [P[0]]; i = 0
    while i < len(P) - 1:
        j = len(P) - 1
        while j > i + 1 and not free_fn(P[i], P[j]):
            j -= 1
        out.append(P[j]); i = j
    return np.asarray(out)


def plan_legs(vertices: np.ndarray, yaw0: float, final_yaw: float, dist_fn, poly, sigma: float,
              dist_fn_last=None) -> Dict:
    """Legs for a polyline: at each vertex turn in place to the next segment's direction only where the swept circle clears
    FURNITURE_M + sigma; otherwise keep the current heading and step holonomically. Every leg's swept footprint must clear
    FURNITURE_M + sigma; the last leg (final slow approach) is checked with dist_fn_last, a distance field without the target
    surface. Returns {"ok", "legs", "why"}."""
    need = FURNITURE_M + sigma
    legs, yaw = [], float(yaw0)
    V = np.asarray(vertices, float)
    for k in range(len(V) - 1):
        a, b = V[k], V[k + 1]
        want = math.atan2(b[1] - a[1], b[0] - a[0])
        dyaw = (want - yaw + math.pi) % (2 * math.pi) - math.pi
        if abs(dyaw) > math.radians(3.0):
            tc = turn_clearance(dist_fn, poly, *a)
            if tc >= need:
                legs.append({"kind": "turn", "at": a.tolist(), "yaw": want, "clearance_m": round(tc, 3)}); yaw = want
        last = k == len(V) - 2
        sc = sweep_clearance(dist_fn_last if (last and dist_fn_last is not None) else dist_fn, poly, a, b, yaw)
        legs.append({"kind": "move", "from": a.tolist(), "to": b.tolist(), "yaw": yaw, "clearance_m": round(sc, 3)})
        if sc < need:
            return {"ok": False, "legs": legs, "why": f"leg {k} swept clearance {sc:.3f} m < {need:.3f} m"}
    dyaw = (final_yaw - yaw + math.pi) % (2 * math.pi) - math.pi
    if abs(dyaw) > math.radians(3.0):
        tc = turn_clearance(dist_fn, poly, *V[-1])
        if tc < need:
            return {"ok": False, "legs": legs, "why": f"final turn at {V[-1].tolist()} clears {tc:.3f} m < {need:.3f} m"}
        legs.append({"kind": "turn", "at": V[-1].tolist(), "yaw": final_yaw, "clearance_m": round(tc, 3)})
    return {"ok": True, "legs": legs, "why": None}


# sensing noise (1 sigma): Livox MID-360 spec (range 0.02 m, angle 0.15 deg); D435 depth ~2 % RMS at 2 m, quadratic in range
MID360_RANGE_SIGMA_M, MID360_ANGLE_SIGMA_RAD = 0.02, math.radians(0.15)
D435_SIGMA_PER_M2 = 0.01


def point_noise_2sigma(source: int, range_m: float) -> float:
    """2-sigma position noise of one return: source 0 = MID-360, 1 = head D435 depth."""
    if source == 0:
        return 2.0 * math.hypot(MID360_RANGE_SIGMA_M, range_m * MID360_ANGLE_SIGMA_RAD)
    return 2.0 * D435_SIGMA_PER_M2 * range_m ** 2


def sensed_clearance(pts_body: np.ndarray, poly: np.ndarray, self_tol: float = 0.02,
                     exempt_body: Optional[Callable[[np.ndarray], np.ndarray]] = None, meta: Optional[np.ndarray] = None) -> Dict:
    """Robot-centric footprint-edge clearance from sensor points in the pelvis frame (N x 2 or N x 3, already height-filtered).
    Points inside the footprint grown by self_tol are the robot's own body, arms and tray and are dropped. meta (N x 2:
    source, range) adds the scan's noise term: max(spec 2-sigma of the nearest return, 2 x the measured scatter of the
    returns within 5 cm of it); the gate is FURNITURE_M + that term."""
    P = np.asarray(pts_body, float)[:, :2]
    M = None if meta is None else np.asarray(meta, float)
    if len(P) == 0:
        return {"clearance_m": float("inf"), "n": 0, "dropped_self": 0}
    poly = np.asarray(poly, float)
    c = poly.mean(0); grown = c + (poly - c) * (1.0 + self_tol / max(1e-6, float(np.min(np.linalg.norm(poly - c, axis=1)))))
    own = inside(P, grown)
    Q = P[~own]; MQ = None if M is None else M[~own]
    if exempt_body is not None and len(Q):
        keep = ~exempt_body(Q); Q = Q[keep]; MQ = None if MQ is None else MQ[keep]
    if len(Q) == 0:
        return {"clearance_m": float("inf"), "n": 0, "dropped_self": int(own.sum())}
    d = np.full(len(Q), np.inf)
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        ab = b - a; u = np.clip(((Q - a) @ ab) / (ab @ ab), 0, 1)
        d = np.minimum(d, np.linalg.norm(Q - (a + u[:, None] * ab), axis=1))
    i = int(np.argmin(d))
    out = {"clearance_m": float(d[i]), "nearest_body": np.round(Q[i], 3).tolist(), "n": int(len(Q)), "dropped_self": int(own.sum())}
    if MQ is not None:
        spec = point_noise_2sigma(int(MQ[i, 0]), float(MQ[i, 1]))
        near = np.linalg.norm(Q - Q[i], axis=1) <= 0.05
        meas = 2.0 * float(np.std(d[near])) if int(near.sum()) >= 5 else 0.0
        out.update(noise_m=round(max(spec, meas), 4), noise_spec_2sigma_m=round(spec, 4), noise_measured_2sigma_m=round(meas, 4),
                   nearest_source="mid360" if int(MQ[i, 0]) == 0 else "head_depth", nearest_range_m=round(float(MQ[i, 1]), 3))
    return out


def plan_graph(dist_main, dist_goal, poly, need: float, start, yaw_start: float, goal, yaw_goal: float, region,
               spacing: float = 0.15, max_leg: float = 4.0, goal_leg: float = 1.0):
    """Shortest sequence of straight legs from start (fixed heading, no turn allowed there) to goal (arriving with yaw_goal):
    intermediate nodes are turn spots on a grid whose swept circle clears `need`; each leg keeps one heading (the leg's
    direction after an in-place turn) and its swept footprint must clear `need`. The goal leg (final slow approach, at most
    goal_leg long) is checked against dist_goal, a field without the target surface. Returns [(from, to, heading, clearance)]."""
    import heapq
    rsw = swept_radius(poly)
    G_ = np.array([(x, y) for x in np.arange(region[0], region[1], spacing) for y in np.arange(region[2], region[3], spacing)])
    T = [tuple(p) for p in G_[(np.asarray(dist_main(G_)) - rsw) >= need]]
    nodes = [tuple(start)] + T + [tuple(goal)]; iS, iG = 0, len(nodes) - 1
    best, prev, pq, cache = {iS: 0.0}, {}, [(0.0, iS)], {}

    def edge(i, j):
        a, b = np.array(nodes[i]), np.array(nodes[j]); L = float(np.linalg.norm(b - a))
        if L < 1e-6 or L > (goal_leg if j == iG else max_leg):
            return None
        if j == iG:
            yaw, df = yaw_goal, dist_goal
            if i == iS and abs((yaw_start - yaw + math.pi) % (2 * math.pi) - math.pi) > 0.05:
                return None
        else:
            df = dist_main; yaw = yaw_start if i == iS else math.atan2(b[1] - a[1], b[0] - a[0])
        c = sweep_clearance(df, poly, a, b, yaw)
        return (L + (0.0 if i == iS else 0.3), yaw, c) if c >= need else None
    while pq:
        dc, i = heapq.heappop(pq)
        if i == iG:
            break
        if dc > best.get(i, 1e9):
            continue
        for j in range(1, len(nodes)):
            if j == i or (j != iG and np.linalg.norm(np.array(nodes[j]) - np.array(nodes[i])) > max_leg):
                continue
            if (i, j) not in cache:
                cache[(i, j)] = edge(i, j)
            e_ = cache[(i, j)]
            if e_ is not None and dc + e_[0] < best.get(j, 1e9):
                best[j] = dc + e_[0]; prev[j] = (i, e_); heapq.heappush(pq, (best[j], j))
    if iG not in prev:
        return None
    out, j = [], iG
    while j != iS:
        i, e_ = prev[j]; out.append((list(nodes[i]), list(nodes[j]), float(e_[1]), float(e_[2]))); j = i
    return out[::-1]
