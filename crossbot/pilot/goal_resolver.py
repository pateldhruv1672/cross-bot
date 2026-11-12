"""Memory -> navigation goal: turn an object's fused map-frame pose from the graph memory (crossbot/memory, MemoryGraph
.poses) into a Nav2 goal for a robot, or refuse with reasons. This is the last link of perception -> memory -> Nav2;
it never invents a pose.

Rules (all checked, each refusal names the rule):
  * the estimate must be in the shared ``map`` frame (memory stores map-frame poses only; the coffee-lab lab frame is
    the Nav2 map frame);
  * authored layout priors (``status == 'layout'``) are only used when the caller passes ``allow_layout=True``, and the
    goal then says ``source='layout'``; measured estimates say ``source='perception'``;
  * ``missing`` is refused; ``possibly_moved`` is refused unless ``allow_possibly_moved`` (the caller should search);
  * measured estimates older than ``max_age_s`` (same clock as the memory stamps) or with position std above
    ``max_std_m`` are refused;
  * the approach pose is the free position at ``standoff`` from the object (robot radius + object half-extent + margin
    + 2 std) closest to the robot, facing the object, checked on the Nav2 map with people discs
    (crossbot.pilot.preflight). Goal tolerance grows with the estimate's uncertainty.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field
from typing import Optional, Sequence

import numpy as np

from .preflight import straight_path_clearance

MAP_FRAME = "map"


class GoalRefused(ValueError):
    def __init__(self, rule: str, detail: str):
        super().__init__(f"{rule}: {detail}")
        self.rule, self.detail = rule, detail


@dataclass
class NavGoal:
    entity_id: str
    label: str
    robot: str
    frame: str
    x: float
    y: float
    yaw: float
    target_xyz: list
    source: str                 # perception | layout
    status: str
    std_m: float
    last_seen_s: float
    age_s: Optional[float]
    standoff_m: float
    goal_tolerance_m: float
    observers: list = field(default_factory=list)
    n_obs: int = 0
    candidates_checked: int = 0

    def as_waypoint(self):
        return (self.x, self.y, self.yaw)

    def as_pose_stamped(self, stamp_s: float) -> dict:
        """geometry_msgs/PoseStamped as a dict (frame 'map'); the caller converts to the message."""
        return {"header": {"frame_id": self.frame, "stamp": {"sec": int(stamp_s), "nanosec": int(round((stamp_s % 1) * 1e9))}},
                "pose": {"position": {"x": self.x, "y": self.y, "z": 0.0},
                         "orientation": {"x": 0.0, "y": 0.0, "z": math.sin(self.yaw / 2), "w": math.cos(self.yaw / 2)}}}

    def to_dict(self):
        return asdict(self)


def _disc_free(m, xy, radius) -> bool:
    occ, res, (ox, oy) = m["occupied"], m["res"], m["origin"]
    h, w = occ.shape
    r = int(math.ceil(radius / res))
    r0, c0 = int((xy[1] - oy) / res), int((xy[0] - ox) / res)
    for dr in range(-r, r + 1):
        for dc in range(-r, r + 1):
            if (dr * res) ** 2 + (dc * res) ** 2 > radius ** 2:
                continue
            rr, cc = r0 + dr, c0 + dc
            if rr < 0 or cc < 0 or rr >= h or cc >= w or occ[rr, cc]:
                return False
    return True


def resolve_goal(poses: dict, entity_id: str, robot: str, robot_xy: Sequence[float], m: dict, now_s: Optional[float],
                 *, label: str = "", robot_radius_m: float = 0.35, margin_m: float = 0.15, allow_layout: bool = False,
                 allow_possibly_moved: bool = False, allow_last_seen: bool = False, max_age_s: float = 300.0, max_std_m: float = 0.25,
                 n_angles: int = 36) -> NavGoal:
    """``poses``: MemoryGraph.poses (entity id -> PoseEstimate). ``m``: map from preflight.load_map / with_discs."""
    est = poses.get(entity_id)
    if est is None:
        raise GoalRefused("unknown_entity", f"no pose for {entity_id!r} in memory")
    frame = getattr(est, "frame", MAP_FRAME)
    if frame != MAP_FRAME:
        raise GoalRefused("frame", f"estimate is in {frame!r}, need {MAP_FRAME!r}")
    status = est.status
    if status == "merged":
        raise GoalRefused("merged", "resolve the entity through MemoryGraph.canonical before requesting a goal")
    if status == "last_seen" and not allow_last_seen:
        raise GoalRefused("last_seen", f"{entity_id} is only a historical location; request a search explicitly")
    if status not in ("layout", "confirmed", "possibly_moved", "missing", "last_seen"):
        raise GoalRefused("status", f"unsupported pose status {status!r}")
    source = "layout" if status == "layout" else "perception"
    if status == "layout" and not allow_layout:
        raise GoalRefused("layout_prior_only", f"{entity_id} has only an authored layout pose (no observation); pass allow_layout to use the prior")
    if status == "missing":
        raise GoalRefused("missing", f"{entity_id} was looked for and not seen ({est.misses} misses)")
    if status == "possibly_moved" and not allow_possibly_moved:
        raise GoalRefused("possibly_moved", f"{entity_id} may have moved (confidence {est.confidence:.2f}); search before navigating")
    std = float(est.std)
    age = None
    if source == "perception":
        if now_s is None:
            raise GoalRefused("clock", "now_s is required to check the age of a measured estimate")
        age = float(now_s) - float(est.last_seen)
        if age < -1.0:
            raise GoalRefused("clock", f"estimate is {-age:.1f} s in the future: clocks differ (memory stamps vs now_s)")
        if age > max_age_s:
            raise GoalRefused("stale", f"last seen {age:.0f} s ago (> {max_age_s:.0f} s)")
        if std > max_std_m:
            raise GoalRefused("uncertain", f"position std {std:.3f} m > {max_std_m} m")
    p = np.asarray(est.position, float)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise GoalRefused("invalid_pose", f"position {est.position}")
    half = 0.5 * float(max(est.extent[0], est.extent[1])) if est.extent else 0.0
    standoff = robot_radius_m + half + margin_m + 2.0 * std
    best, best_d = None, None
    for k in range(n_angles):
        a = 2 * math.pi * k / n_angles
        xy = (p[0] + standoff * math.cos(a), p[1] + standoff * math.sin(a))
        if not _disc_free(m, xy, robot_radius_m):
            continue
        d = math.hypot(xy[0] - robot_xy[0], xy[1] - robot_xy[1])
        if best is None or d < best_d:
            best, best_d = xy, d
    if best is None:
        raise GoalRefused("no_free_approach", f"no free pose {standoff:.2f} m from {entity_id} at ({p[0]:.2f}, {p[1]:.2f}) for radius {robot_radius_m} m")
    yaw = math.atan2(p[1] - best[1], p[0] - best[0])
    return NavGoal(entity_id, label or entity_id, robot, MAP_FRAME, round(float(best[0]), 3), round(float(best[1]), 3), round(float(yaw), 4),
                   [round(float(v), 4) for v in p], source, status, round(std, 4), float(est.last_seen),
                   None if age is None else round(age, 3), round(standoff, 3), round(max(0.20, 2.0 * std), 3),
                   list(getattr(est, "observers", []) or []), int(getattr(est, "n_obs", 0)), n_angles)


LAST_SEEN_SPEED_MPS = 0.3     # assumed walking drift of a person since last seen (search radius growth)
LAST_SEEN_MAX_RADIUS_M = 3.0


def resolve_memory_goal(graph, entity_id: str, robot: str, robot_xy: Sequence[float], m: dict, now_s: float,
                        reload: Optional[bool] = None, **kwargs) -> NavGoal:
    """Preferred graph-aware entry: expire dynamic tracks, canonicalize merged ids, then resolve.

    A last-seen person is refused by default. Explicit allow_last_seen=True produces a search
    goal whose status remains last_seen, never a confident current-customer location.
    now_s must use the observation clock. Replayed observations are not live sightings.
    """
    if not math.isfinite(float(now_s)):
        raise GoalRefused("clock", "now_s must be finite")
    if reload if reload is not None else getattr(graph, "store", None) is not None:
        graph.reload()            # other processes write the namespace; the in-process mirror only sees its own writes
    graph.refresh_dynamic(now_s)  # not read-only: first expiry writes a presence 'last_seen' fact (idempotent later)
    eid = graph.canonical(entity_id)
    age = graph.last_seen_age(eid, now_s)
    goal = resolve_goal(graph.poses, eid, robot, robot_xy, m, now_s, **kwargs)
    if age is not None:
        goal.age_s = round(float(age), 3)
    if goal.status == "last_seen":   # memory keeps the final-window std; grow the search radius with age ourselves
        goal.goal_tolerance_m = round(min(LAST_SEEN_MAX_RADIUS_M, goal.goal_tolerance_m + LAST_SEEN_SPEED_MPS * float(age or 0.0)), 3)
    return goal
