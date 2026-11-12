"""Adapter: real m-explore-ros2 explore_lite frontier search -> executor frontiers (no second goal selector).

explore_lite (upstream 326cf8a, built on the Spark by the nav2 workstream) runs in its own namespace with visualize:=true
and its NavigateToPose action pointed at a *shadow* server that accepts goals but never moves the robot, and with a very
large progress_timeout so it never blacklists frontiers it is not actually pursuing. Its frontier markers
(explore/frontiers, MarkerArray: per frontier a POINTS marker with the frontier's UNKNOWN cells and a SPHERE marker at
the centroid; red POINTS = on explore_lite's blacklist) become the executor's candidate list, so the Go2 executor owns
every goal. Frontier geometry stays explore_lite's.
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional

import numpy as np


def frontiers_from_markers(markers: Iterable, T_world_frame: Optional[np.ndarray] = None, resolution: float = 0.05) -> List[dict]:
    """markers: visualization_msgs/Marker-like objects (type 8 = POINTS, 2 = SPHERE, action 0 = ADD), in explore_lite's
    costmap frame. Returns [{x, y, cells, blacklisted, rank, origin}] in world (T_world_frame: 3x3 SE(2))."""
    T = np.eye(3) if T_world_frame is None else np.asarray(T_world_frame, float)
    pts, sph = {}, {}
    for m in markers:
        if getattr(m, "action", 0) != 0 or getattr(m, "ns", "frontiers") != "frontiers":
            continue
        if m.type == 8:
            pts[m.id] = m
        elif m.type == 2:
            sph[m.id] = m
    out = []
    for rank, (pid, pm) in enumerate(sorted(pts.items())):
        sm = sph.get(pid + 1)
        if sm is not None:
            cx, cy = sm.pose.position.x, sm.pose.position.y
        else:
            arr = np.array([[p.x, p.y] for p in pm.points]) if pm.points else np.zeros((1, 2))
            cx, cy = float(arr[:, 0].mean()), float(arr[:, 1].mean())
        w = T @ np.array([cx, cy, 1.0])
        red = getattr(pm.color, "r", 0) > 0.5 and getattr(pm.color, "b", 0) < 0.5
        out.append({"x": float(w[0]), "y": float(w[1]), "cells": len(pm.points), "blacklisted": bool(red), "rank": rank,
                    "origin": "explore_lite"})
    return out
