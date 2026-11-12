"""Mission and map metrics (pure NumPy, unit-tested). Poses are (x, y, yaw); the map frame is the robot's pose at the
start of mapping, so world <-> map is a fixed planar transform known in the test world."""
from __future__ import annotations
import math
from typing import Dict, List, Sequence
import numpy as np

from .world import Box, perimeter_samples, surface_distance


def world_to_map(p_world: Sequence[float], map_origin_world: Sequence[float]) -> List[float]:
    ox, oy, oyaw = map_origin_world
    c, s = math.cos(oyaw), math.sin(oyaw)
    dx, dy = p_world[0] - ox, p_world[1] - oy
    yaw = (p_world[2] - oyaw) if len(p_world) > 2 else 0.0
    return [c * dx + s * dy, -s * dx + c * dy, math.atan2(math.sin(yaw), math.cos(yaw))]


def map_to_world(p_map: Sequence[float], map_origin_world: Sequence[float]) -> List[float]:
    ox, oy, oyaw = map_origin_world
    c, s = math.cos(oyaw), math.sin(oyaw)
    yaw = (p_map[2] + oyaw) if len(p_map) > 2 else oyaw
    return [ox + c * p_map[0] - s * p_map[1], oy + s * p_map[0] + c * p_map[1], math.atan2(math.sin(yaw), math.cos(yaw))]


def path_length(xy: np.ndarray) -> float:
    xy = np.asarray(xy, float)
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()) if len(xy) > 1 else 0.0


def waypoint_report(traj_xy: np.ndarray, waypoints_xy: np.ndarray, tol: float) -> List[Dict]:
    """For each waypoint (in order) the closest approach of the trajectory after the previous waypoint's approach."""
    out, start = [], 0
    traj_xy = np.asarray(traj_xy, float)
    for w in np.asarray(waypoints_xy, float):
        d = np.linalg.norm(traj_xy[start:] - w, axis=1)
        if len(d) == 0:
            out.append({"min_dist": float("inf"), "reached": False}); continue
        i = int(np.argmin(d))
        out.append({"min_dist": float(d[i]), "reached": bool(d[i] <= tol)})
        start += i
    return out


def occupied_points(grid: np.ndarray, resolution: float, origin_xy: Sequence[float], origin_yaw: float = 0.0, thresh: int = 65) -> np.ndarray:
    """Centres (N, 2) of occupied cells of a nav_msgs/OccupancyGrid (row-major, row 0 at origin) in the grid's frame."""
    iy, ix = np.nonzero(np.asarray(grid) >= thresh)
    lx, ly = (ix + 0.5) * resolution, (iy + 0.5) * resolution
    c, s = math.cos(origin_yaw), math.sin(origin_yaw)
    return np.stack([origin_xy[0] + c * lx - s * ly, origin_xy[1] + s * lx + c * ly], 1)


def map_accuracy(occ_world: np.ndarray, boxes: Sequence[Box], within: float = 0.10) -> Dict:
    """Precision: distance of every occupied cell to the true geometry. Coverage: fraction of the true in-lab outline
    (inner wall faces and obstacle sides, every 5 cm) with an occupied cell within `within`, overall and per object."""
    if len(occ_world) == 0:
        return {"occupied_cells": 0}
    d = surface_distance(occ_world[:, 0], occ_world[:, 1], boxes)
    per, names = perimeter_samples(boxes)
    # nearest occupied cell for every outline sample (chunked brute force; maps are small)
    nn = np.empty(len(per))
    for i in range(0, len(per), 2048):
        q = per[i:i + 2048]
        nn[i:i + 2048] = np.sqrt(((q[:, None, :] - occ_world[None]) ** 2).sum(-1)).min(1)
    covered = nn <= within
    names = np.asarray(names)
    per_obj = {n: round(float(covered[names == n].mean()), 3) for n in dict.fromkeys(names)}
    return {"occupied_cells": int(len(occ_world)), "cell_error_median_m": round(float(np.median(d)), 4),
            "cell_error_p95_m": round(float(np.percentile(d, 95)), 4), "cells_within_m": within,
            "cells_within_fraction": round(float((d <= within).mean()), 4),
            "outline_coverage": round(float(covered.mean()), 4), "outline_coverage_per_object": per_obj}
