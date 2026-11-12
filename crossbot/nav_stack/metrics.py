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


def ordered_waypoint_report(trajectory: np.ndarray, waypoints_xy: np.ndarray, tol: float) -> List[Dict]:
    """Strict ordered arrival (evaluation, ground truth). trajectory rows [t, x, y, ...].

    Waypoint k is reached IN ORDER at the first sample within `tol` that comes at or after the sample where waypoint k-1
    was reached in order (k = 0: from the start). If an earlier waypoint is never reached in order, the later ones are not
    reached in order either. Also reported: the closest approach over the whole run (any order) and whether the waypoint
    was only visited out of order (live8: wp2 passed at 0.073 m before wp1, then missed by 0.266 m after wp1)."""
    run = np.asarray(trajectory, float)
    out, start, ok = [], 0, True
    for w in np.asarray(waypoints_xy, float)[:, :2]:
        d_all = np.linalg.norm(run[:, 1:3] - w, axis=1) if len(run) else np.zeros(0)
        any_i = int(np.argmin(d_all)) if len(d_all) else None
        rec = {"min_dist_any": float(d_all[any_i]) if any_i is not None else float("inf"),
               "t_closest_any": float(run[any_i, 0]) if any_i is not None else None,
               "reached_any_order": bool(len(d_all) and d_all[any_i] <= tol)}
        seg = d_all[start:]
        if ok and len(seg):
            j = int(np.argmin(seg))
            rec["min_dist"] = float(seg[j])                         # closest approach after the previous in-order arrival
            hit = np.nonzero(seg <= tol)[0]
            if len(hit):
                start += int(hit[0])
                rec.update(reached=True, t_reached=float(run[start, 0]))
            else:
                ok = False
                rec.update(reached=False, t_reached=None)
        else:
            ok = False
            rec.update(min_dist=float("inf") if not len(seg) else float(seg.min()), reached=False, t_reached=None)
        rec["visited_out_of_order_only"] = bool(rec["reached_any_order"] and not rec["reached"])
        out.append(rec)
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


def mission_evidence(trajectory, waypoints, tolerance, nav_succeeded, missed_waypoints, collisions):
    """Evaluation-only evidence. Missing sensors are unknown, not zero/error-free.

    trajectory: [stamp, world_x, world_y, world_yaw] rows received DURING the mission.
    collisions: measured cumulative count, or None if no monitor message arrived.
    Nav2's action status alone never establishes physical arrival or collision freedom.
    """
    run = np.asarray(trajectory, dtype=float).reshape((-1, 4))
    wps = np.asarray(waypoints, dtype=float).reshape((-1, 3))
    if not len(wps) or not np.isfinite(wps).all() or not np.isfinite(run).all():
        raise ValueError("finite trajectory and at least one finite waypoint required")
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    if collisions is not None and (not isinstance(collisions, (int, np.integer)) or collisions < 0):
        raise ValueError("collisions must be a nonnegative count or None")
    has_gt = bool(len(run))
    rep = ordered_waypoint_report(run, wps[:,:2], tolerance) if has_gt else [
        {"min_dist": None, "reached": None} for _ in wps]
    action_ok = bool(nav_succeeded and not missed_waypoints)
    missing = ([] if has_gt else ["ground_truth_odometry_during_mission"])
    if collisions is None: missing.append("collision_monitor")
    failed = not action_ok or (has_gt and not all(x["reached"] for x in rep)) or (collisions is not None and collisions > 0)
    verification = "failed" if failed else ("unverified" if missing else "passed")
    last = run[-1] if has_gt else None
    return {
        "navigation_action_succeeded": action_ok,
        "ground_truth_samples": int(len(run)),
        "collision_monitor_available": collisions is not None,
        "verification": verification,
        "missing_evidence": missing,
        "success": verification == "passed",
        "waypoints_in_order": bool(has_gt and all(x["reached"] for x in rep)),
        "waypoint_rule": "strict order: each waypoint within tolerance at or after the previous waypoint's first in-order arrival (ground truth)",
        "waypoints": [{"world": w.tolist(), **r} for w,r in zip(wps,rep)],
        "collisions": int(collisions) if collisions is not None else None,
        "path_length_m": round(path_length(run[:,1:3]),3) if has_gt else None,
        "straight_line_m": round(path_length(np.vstack([run[:1,1:3],wps[:,:2]])),3) if has_gt else None,
        "final_position_error_m": round(float(np.linalg.norm(last[1:3]-wps[-1,:2])),3) if has_gt else None,
        "final_yaw_error_rad": round(abs(math.atan2(math.sin(last[3]-wps[-1,2]),math.cos(last[3]-wps[-1,2]))),3) if has_gt else None,
    }


def scan_stream_stats(header_stamps, receive_times):
    """Gaps and latency of a sensor stream (sim seconds). header_stamps: message stamps; receive_times: node clock at
    reception. Large gaps starve consumers that time-stamp from the stream (slam_toolbox map->odom without restamp)."""
    s = np.asarray(header_stamps, float)
    r = np.asarray(receive_times, float)
    if len(s) != len(r):
        raise ValueError("one receive time per stamp required")
    if len(s) < 2:
        return {"messages": int(len(s)), "rate_hz": None, "max_gap_s": None, "gap_p99_s": None, "gaps_over_0p5s": None, "lag_p50_s": None,
                "lag_p95_s": None, "lag_max_s": None}
    gaps = np.diff(s)
    lag = r - s
    span = float(s[-1] - s[0])
    return {"messages": int(len(s)), "rate_hz": round((len(s) - 1) / span, 2) if span > 0 else None,
            "max_gap_s": round(float(gaps.max()), 3), "gap_p99_s": round(float(np.percentile(gaps, 99)), 3),
            "gaps_over_0p5s": int((gaps > 0.5).sum()),
            "lag_p50_s": round(float(np.median(lag)), 3), "lag_p95_s": round(float(np.percentile(lag, 95)), 3),
            "lag_max_s": round(float(lag.max()), 3)}
