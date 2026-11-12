"""Pre-flight checks on the coffee_lab Nav2 map (envs/coffee_lab/maps/coffee_lab.yaml): is a straight walk from a
dock free of static obstacles for a robot of a given radius? The launcher shortens or skips a walk phase that is not."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def read_pgm(path) -> np.ndarray:
    data = Path(path).read_bytes()
    tokens, i = [], 0
    while len(tokens) < 4:
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b"#":
            while data[i:i + 1] not in (b"\n", b""):
                i += 1
            continue
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        tokens.append(data[i:j]); i = j
    i += 1
    magic, w, h, maxv = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    if magic != b"P5":
        raise ValueError("only binary P5 PGM is supported")
    dt = np.uint8 if maxv < 256 else ">u2"
    return np.frombuffer(data[i:], dtype=dt, count=w * h).reshape(h, w)


def load_map(yaml_path):
    import yaml
    y = yaml.safe_load(Path(yaml_path).read_text())
    img = read_pgm(Path(yaml_path).parent / y["image"])
    occ = img.astype(float) / 255.0
    if not y.get("negate", 0):
        occ = 1.0 - occ                       # map_server: dark = occupied
    occupied = occ > float(y["occupied_thresh"])
    return {"occupied": np.flipud(occupied), "res": float(y["resolution"]), "origin": [float(v) for v in y["origin"][:2]]}


def straight_path_clearance(m, start_xy, yaw_rad, distance, radius, step=0.02) -> float:
    """How far (m, <= distance) the robot can go straight from ``start_xy`` along ``yaw_rad`` before a disc of
    ``radius`` touches an occupied or out-of-map cell. Row 0 of ``occupied`` is the map's lowest y."""
    occ, res, (ox, oy) = m["occupied"], m["res"], m["origin"]
    h, w = occ.shape
    r_cells = int(math.ceil(radius / res))
    offs = [(dr, dc) for dr in range(-r_cells, r_cells + 1) for dc in range(-r_cells, r_cells + 1)
            if (dr * res) ** 2 + (dc * res) ** 2 <= radius ** 2]
    d = 0.0
    while d <= distance + 1e-9:
        x = start_xy[0] + d * math.cos(yaw_rad); y = start_xy[1] + d * math.sin(yaw_rad)
        r0, c0 = int((y - oy) / res), int((x - ox) / res)
        for dr, dc in offs:
            r, c = r0 + dr, c0 + dc
            if r < 0 or c < 0 or r >= h or c >= w or occ[r, c]:
                return max(0.0, d - step)
        d += step
    return distance


def with_discs(m, discs):
    """Copy of map ``m`` with extra occupied discs ``[(x, y, radius), ...]`` (people and other obstacles the static
    Nav2 map leaves out on purpose)."""
    occ = m["occupied"].copy()
    res, (ox, oy) = m["res"], m["origin"]
    h, w = occ.shape
    ys = oy + (np.arange(h) + 0.5) * res
    xs = ox + (np.arange(w) + 0.5) * res
    X, Y = np.meshgrid(xs, ys)
    for x, y, r in discs:
        occ |= (X - x) ** 2 + (Y - y) ** 2 <= r * r
    return {"occupied": occ, "res": res, "origin": [ox, oy]}


class ForwardGuard:
    """Runtime guard for scripted or external velocity commands: zeroes forward motion when the straight path along
    the current heading is blocked within ``stop_distance`` (+ ``radius`` footprint) on the map. It never steers or
    plans; it only refuses to drive into a known obstacle and reports it. Checked at most every ``period_s``."""

    def __init__(self, m, radius=0.40, stop_distance=0.30, period_s=0.1):
        self.m, self.radius, self.stop, self.period = m, radius, stop_distance, period_s
        self.last_t, self.blocked, self.clear = -1e9, False, None
        self.events = []

    def filter(self, t, xy, yaw, vx, vy, wz):
        if vx <= 0.0:
            return vx, vy, wz, False
        if t - self.last_t >= self.period:
            look = self.stop + max(0.0, vx) * 0.5
            self.clear = straight_path_clearance(self.m, xy, yaw, look, self.radius)
            was = self.blocked
            self.blocked = self.clear < look - 1e-9
            self.last_t = t
            if self.blocked and not was:
                self.events.append({"t": round(t, 3), "xy": [round(float(xy[0]), 3), round(float(xy[1]), 3)], "yaw_deg": round(math.degrees(yaw), 1),
                                    "clear_m": round(self.clear, 3), "lookahead_m": round(look, 3)})
        if self.blocked:
            return 0.0, vy, wz, True
        return vx, vy, wz, False
