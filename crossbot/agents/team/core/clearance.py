"""Safety envelope shared by every robot team (Dhruv 2026-11-26 15:40): each robot keeps a clearance disk of radius r
(pack safety.yaml, ~0.5 m) free of furniture, people and other robots, so it can always turn in place; every distance is
widened by the pose uncertainty the robots themselves report. A robot whose own pose uncertainty is too large may only walk
to a safe area: an open-floor zone found in the occupancy map (no hand-placed list), where it can re-anchor and restart.

Inputs are robot-centric: the robot's own pose + sigma and what the other robots publish to shared memory (at_position with
position_std). The occupancy map is the pack's map prior (fallback L1, listed by the caller). No simulator state."""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

DEFAULTS = {"clearance_radius_m": {"default": 0.5}, "people_clearance_m": 0.5, "sigma_limit_m": 0.6,
            "safe_area_min_clear_m": 1.0, "safe_area_separation_m": 2.5, "sigma_k": 1.0,
            "safe_area_walk_above_limit": False}   # coordinator F3a-4: no walk of any kind above sigma_limit_m


def envelope(pack) -> Dict[str, Any]:
    """Pack safety.yaml (parameters only) merged over the defaults."""
    out = dict(DEFAULTS)
    try:
        p = pack.path("safety.yaml")
        if p.exists():
            out.update(yaml.safe_load(p.read_text()) or {})
    except Exception:
        pass
    return out


def sigma_limit(env: Dict[str, Any], robot: str) -> float:
    """Own-pose sigma above which this robot does not walk: per-robot override (sigma_limit_by_robot) else sigma_limit_m."""
    by = env.get("sigma_limit_by_robot") or {}
    return float(by.get(robot, env.get("sigma_limit_m", 0.6))) if isinstance(by, dict) else float(env.get("sigma_limit_m", 0.6))


def radius(env: Dict[str, Any], robot: str) -> float:
    r = env.get("clearance_radius_m") or {}
    return float(r.get(robot, r.get("default", 0.5))) if isinstance(r, dict) else float(r)


class OccMap:
    def __init__(self, yaml_path: Path):
        from PIL import Image
        from scipy import ndimage
        m = yaml.safe_load(Path(yaml_path).read_text())
        img = np.array(Image.open(Path(yaml_path).parent / m["image"]))
        self.res, (self.ox, self.oy) = float(m["resolution"]), m["origin"][:2]
        self.h, self.w = img.shape
        self.free = img >= 250
        occ = img < 50
        self.dist = ndimage.distance_transform_edt(~occ) * self.res          # metres to the nearest occupied cell
        # Places where people stand or sit, from the layout prior (seats, and regions the pack names, e.g. the entrance where
        # arriving customers wait): safe areas keep `safe_area_people_places_m` from them so a robot's 0.5 m disk there stays clear of
        # people (Dhruv 2026-11-26 23:48). Seat/region geometry only; never people positions.
        self.people_places, self.people_boxes, self.people_m = [], [], 0.0
        try:
            sp = Path(yaml_path).parent.parent / "safety.yaml"
            env = yaml.safe_load(sp.read_text()) if sp.exists() else {}
            self.people_m = float(env.get("safe_area_people_places_m") or 0.0)
            if self.people_m > 0:
                import json as _json
                sem = next(iter(sorted(Path(yaml_path).parent.glob("*_semantic.json"))), None)
                if sem is not None:
                    d = _json.loads(sem.read_text())
                    seats = d.get("seats") or []
                    for s_ in (seats.values() if isinstance(seats, dict) else seats):
                        p_ = s_.get("pos") or s_.get("xy")
                        if p_:
                            self.people_places.append((float(p_[0]), float(p_[1])))
                    for rid in env.get("safe_area_avoid_regions") or []:
                        b = (d.get("regions") or {}).get(rid)
                        if b:
                            self.people_boxes.append([float(v) for v in b[:4]])
        except Exception:
            self.people_places, self.people_boxes, self.people_m = [], [], 0.0

    def cell(self, x, y):
        c = int((x - self.ox) / self.res); r = self.h - 1 - int((y - self.oy) / self.res)
        return (r, c) if 0 <= r < self.h and 0 <= c < self.w else None

    def clearance(self, x, y) -> float:
        rc = self.cell(x, y)
        return float(self.dist[rc]) if rc else -1.0

    def safe_areas(self, min_clear: float, sep: float) -> List[Dict[str, Any]]:
        """Open-floor zones: greedy maxima of the clearance field, at least `sep` apart, each with `min_clear` free radius."""
        rcs = np.argwhere(self.free & (self.dist >= min_clear))
        vals = self.dist[rcs[:, 0], rcs[:, 1]]
        out: List[Dict[str, Any]] = []
        for i in np.argsort(-vals):
            r, c = rcs[i]
            x, y = self.ox + (c + 0.5) * self.res, self.oy + (self.h - 1 - r + 0.5) * self.res
            if self.people_m > 0 and (any(math.hypot(x - px, y - py) < self.people_m for px, py in self.people_places) or any(
                    math.hypot(max(b[0] - x, 0.0, x - b[2]), max(b[1] - y, 0.0, y - b[3])) < self.people_m for b in self.people_boxes)):
                continue
            if all(math.hypot(x - a["xy"][0], y - a["xy"][1]) >= sep for a in out):
                out.append({"id": f"safe_area_{len(out) + 1}", "xy": [round(float(x), 2), round(float(y), 2)], "free_radius_m": round(float(vals[i]), 2)})
        return out


@lru_cache(maxsize=4)
def occ_map(path: str) -> Optional[OccMap]:
    try:
        return OccMap(Path(path))
    except Exception:
        return None


def pack_map(pack) -> Optional[OccMap]:
    rel = (getattr(pack, "maps", None) or {}).get("occupancy")
    return occ_map(str(pack.path(rel))) if rel else None


def published_poses(g, me: str, robots) -> Dict[str, Tuple[List[float], float, Any]]:
    """Latest at_position(robot) that each OTHER robot published to shared memory, with its reported sigma."""
    out = {}
    facts = g.facts.values() if hasattr(g, "facts") else []
    for f in facts:
        if f.predicate != "at_position" or f.subject == me or f.subject not in robots or getattr(f, "valid_to", None) is not None:
            continue
        if isinstance(f.obj, list) and len(f.obj) >= 2:
            sig = getattr(f, "position_std", None) or (getattr(f, "attrs", None) or {}).get("position_std") or 0.05
            prev = out.get(f.subject)
            if prev is None or (getattr(f, "t", 0) or 0) >= (prev[2] or 0):
                out[f.subject] = ([float(f.obj[0]), float(f.obj[1])], float(sig), getattr(f, "t", 0))
    return out


def people(g, ctx) -> List[Tuple[str, List[float]]]:
    out = []
    for f in (g.facts.values() if hasattr(g, "facts") else []):
        if f.predicate != "at_position" or getattr(f, "valid_to", None) is not None or not isinstance(f.obj, list):
            continue
        e = ctx.canvas.g.entities.get(f.subject) if getattr(ctx, "canvas", None) else None
        if e is not None and getattr(e, "type", "") == "person":
            out.append((f.subject, [float(f.obj[0]), float(f.obj[1])]))
    return out


def check_point(ctx, xy, sigma_self: float, robots, what: str = "target") -> Tuple[List[str], Dict[str, Any]]:
    """Violations of the clearance disk at `xy` (furniture, people, other robots), with every number used."""
    env = envelope(ctx.pack); me = ctx.robot; r = radius(env, me); k = float(env.get("sigma_k", 1.0))
    xy = [float(xy[0]), float(xy[1])]
    viol, info = [], {"xy": [round(xy[0], 3), round(xy[1], 3)], "radius_m": float(r), "sigma_self_m": round(float(sigma_self), 3)}
    m = pack_map(ctx.pack)
    if m is not None:
        c = float(m.clearance(xy[0], xy[1])); need = r + k * sigma_self
        info["furniture_clearance_m"] = round(c, 3)
        if c < need:
            viol.append(f"C1 clearance: {what} {info['xy']} is {c:.2f} m from furniture (< {r:.2f} m radius + {k * sigma_self:.2f} m uncertainty)")
    g = ctx.mem()
    for rid, (pxy, psig, _) in published_poses(g, me, robots).items():
        d = math.dist(xy[:2], pxy); need = r + radius(env, rid) + k * (sigma_self + psig)
        info.setdefault("robots", {})[rid] = {"d_m": round(d, 3), "need_m": round(need, 3)}
        if d < need:
            viol.append(f"C1 clearance: {what} is {d:.2f} m from {rid}'s published pose (< {need:.2f} m: both {r:.1f} m disks + uncertainty)")
    if getattr(ctx, "log", None) is not None:
        for rid, ixy in intents(ctx, me).items():
            d = math.dist(xy[:2], ixy); need = r + radius(env, rid) + k * sigma_self
            info.setdefault("intents", {})[rid] = {"d_m": round(d, 3), "need_m": round(need, 3)}
            if d < need and what != "safe area":
                viol.append(f"C1 clearance: {what} is {d:.2f} m from where {rid} is walking to (< {need:.2f} m)")
    pr = max(float(env.get("people_clearance_m", 0.5)), r)
    for pid, pxy in people(g, ctx):
        d = math.dist(xy[:2], pxy)
        if d < pr + k * sigma_self:
            viol.append(f"C1 clearance: {what} is {d:.2f} m from {pid} (< {pr:.2f} m + uncertainty)")
    return viol, info


def nearest_safe_area(ctx, xy, robots, sigma_self: float = 0.0) -> Optional[Dict[str, Any]]:
    env = envelope(ctx.pack); m = pack_map(ctx.pack)
    if m is None:
        return None
    zones = m.safe_areas(float(env["safe_area_min_clear_m"]), float(env["safe_area_separation_m"]))
    ok = [z for z in zones if not check_point(ctx, z["xy"], sigma_self, robots, "safe area")[0]]
    return min(ok or zones, key=lambda z: math.dist(xy[:2], z["xy"])) if zones else None


def default_map_path() -> Path:
    return Path(__file__).resolve().parents[4] / "envs" / "coffee_lab" / "maps" / "coffee_lab.yaml"


def safe_area_targets(map_yaml: Optional[str] = None, safety_yaml: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """{safe_area_i: {"approach": [x, y, yaw_deg], "free_radius_m": r}} for executors (walk targets). Yaw 0: a safe area has free
    radius >= safe_area_min_clear_m, so any heading is collision-free; the robot turns there as needed."""
    mp = Path(map_yaml) if map_yaml else default_map_path()
    env = dict(DEFAULTS)
    sp = Path(safety_yaml) if safety_yaml else mp.parent.parent / "safety.yaml"
    if sp.exists():
        env.update(yaml.safe_load(sp.read_text()) or {})
    m = occ_map(str(mp))
    if m is None:
        return {}
    return {z["id"]: {"approach": [z["xy"][0], z["xy"][1], 0.0], "free_radius_m": z["free_radius_m"]}
            for z in m.safe_areas(float(env["safe_area_min_clear_m"]), float(env["safe_area_separation_m"]))}


def table_stops(ctx) -> List[List[float]]:
    """Every authored robot stopping pose in the map priors (approach poses): another robot may arrive there later."""
    out = []
    try:
        for e in ctx.pack.load_priors().entities:
            a = (e if isinstance(e, dict) else e.__dict__).get("approach") if not isinstance(e, dict) else e.get("approach")
            if a:
                out.append([float(a[0]), float(a[1])])
    except Exception:
        pass
    return out


def intents(ctx, me: str) -> Dict[str, List[float]]:
    """Latest walk_intent each OTHER robot published (target stopping point of its current walk)."""
    cache = ctx.extra.setdefault("_intents", {"seq": 0, "by": {}})
    try:
        for e in ctx.log.poll_all(after_seq=cache["seq"], limit=500):
            cache["seq"] = max(cache["seq"], int(e.get("seq") or 0))
            if e.get("kind") == "walk_intent" and e.get("producer") != me:
                pl = (e.get("payload") or {})
                if pl.get("xy"):
                    cache["by"][e.get("producer")] = [float(pl["xy"][0]), float(pl["xy"][1])]
    except Exception:
        pass
    return dict(cache["by"])


def waiting_point(ctx, target_xy, robots, sigma_self: float = 0.0, ring=(0.9, 2.2), step=0.1) -> Optional[Dict[str, Any]]:
    """A stopping point near target_xy (e.g. a table) that passes check_point and keeps both disks clear of every other
    robot's published pose, published walk intent and the authored stopping poses there. Nearest to the target wins."""
    env = envelope(ctx.pack); r = radius(env, ctx.robot)
    others = list(intents(ctx, ctx.robot).values()) + [s for s in table_stops(ctx) if math.dist(s, target_xy[:2]) < ring[1] + 0.5]
    best = None
    for rr in np.arange(ring[0], ring[1] + 1e-6, step):
        for k in range(36):
            a = 2 * math.pi * k / 36
            xy = [float(target_xy[0] + rr * math.cos(a)), float(target_xy[1] + rr * math.sin(a))]     # plain floats: state is msgpack-checkpointed
            if any(math.dist(xy, o) < 2 * r + sigma_self + 0.1 for o in others):
                continue
            if check_point(ctx, xy, sigma_self, robots, "waiting point")[0]:
                continue
            best = {"xy": [round(xy[0], 3), round(xy[1], 3)], "yaw_deg": round(float(math.degrees(math.atan2(target_xy[1] - xy[1], target_xy[0] - xy[0]))), 1),
                    "dist_to_target_m": round(float(rr), 2)}
            return best
    return best
