"""Collider-derived reset height for a rigid object released onto a static support (cup on the machine drip tray).

Reset-only. Given the object's PhysX collision shapes (convex hulls, in the object's prim frame) and the world-frame
collision shapes of the static scene around the intended spot, compute the object's prim-origin height at the intended
xy/yaw so that the lowest point of its colliders sits a declared GEOMETRIC clearance above the highest support surface
under its full footprint. No visual mesh, no whole-machine AABB, no fixed lift.

Exact for convex shapes: the object at origin o overlaps convex shape S iff o lies in the Minkowski difference
S (-) C = {s - c}. Along the vertical line through the intended xy, the highest such o_z (the "column top") is a linear
program over convex weights of the two point sets; above it the shapes are separated. Each (object hull, scene hull)
pair is one small LP (scipy HiGHS); the union of hulls takes the max over pairs.

Geometric gap vs solver rest separation are reported separately. PhysX keeps two shapes at rest at
restOffset_A + restOffset_B (unauthored physxCollision:restOffset = PhysX default 0.0); contacts are generated once the
gap is below contactOffset_A + contactOffset_B. A geometric gap of 0.75 mm with zero rest offsets means the body
drops ~0.75 mm onto the support after release; a geometric gap below the rest separation would be pushed apart.

Rejected (never guessed): no support under the footprint, footprint overhanging the support, support surface not
flat across the footprint, a non-support collider overlapping the object at the spawn pose (lateral/overhead), or a
required change from the nominal height larger than the declared bound.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_CLEARANCE_M = 0.00075          # Dhruv 2026-11-12 14:19 PT: 0.5-1 mm above the tray; nominal 0.75 mm
CLEARANCE_RANGE_M = (0.0005, 0.0010)
PHYSX_DEFAULT_REST_OFFSET_M = 0.0      # unauthored physxCollision:restOffset (-inf sentinel) -> PhysX uses 0
PHYSX_DEFAULT_HULL_VERTEX_LIMIT = 64   # physxConvexHullCollision:hullVertexLimit default
BOTTOM_BAND_M = 0.0005                 # object hull vertices this close to its lowest collider point form the footprint
FLAT_TOL_M = 0.0010                    # support height spread allowed under the footprint
PLANAR_TOL_M = 0.0002                 # an inclined support must be this planar under the footprint
MAX_INCLINE_DEG = 5.0
INCLINED_ENV = "CROSSBOT_SPAWN_INCLINED"   # "highest_point" (default) | "reject"
MAX_RAISE_M = 0.010                    # |required - nominal| bound; beyond it the support is ambiguous
MAX_DROP_M = 0.010
ACTIVE_TOL_M = 0.0001                  # supports within this of the governing one are reported as active
MODE_ENV = "CROSSBOT_SPAWN_HEIGHT"     # "collider" (default) | "legacy" (nominal spec height, the pre-fix behaviour)


@dataclass
class Shape:
    """One PhysX collision shape as a point set whose convex hull PhysX simulates."""
    name: str
    points: np.ndarray                         # (N, 3)
    kind: str = "convexHull"                   # convexHull | cube | cylinder_approx | triangle
    rest_offset: Optional[float] = None        # authored physxCollision:restOffset (None = unauthored)
    contact_offset: Optional[float] = None     # authored physxCollision:contactOffset (None = unauthored/auto)
    hull_vertex_limit: int = PHYSX_DEFAULT_HULL_VERTEX_LIMIT
    approximate: bool = False                  # True when the point set only approximates the simulated shape

    def __post_init__(self):
        self.points = np.asarray(self.points, float).reshape(-1, 3)


def yaw_matrix(yaw_deg: float) -> np.ndarray:
    a = math.radians(float(yaw_deg)); c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_wxyz_matrix(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]; n = math.sqrt(w * w + x * x + y * y + z * z); w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def tilt_deg(q: Sequence[float]) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, float(quat_wxyz_matrix(q)[2, 2])))))


def _lp(c, A_eq, b_eq):
    from scipy.optimize import linprog
    r = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    return r


def column_top(support: np.ndarray, obj_rel: np.ndarray, xy: Sequence[float]) -> Optional[float]:
    """Highest object-origin z at origin xy for which conv(obj_rel)+o still meets conv(support); None if the vertical
    line misses the Minkowski difference (the shapes never overlap at this xy). obj_rel: object points relative to its
    origin (already rotated and scaled)."""
    S = np.asarray(support, float); C = np.asarray(obj_rel, float); ns, nc = len(S), len(C)
    lo = S[:, :2].min(0) - C[:, :2].max(0); hi = S[:, :2].max(0) - C[:, :2].min(0)
    if np.any(np.asarray(xy) < lo - 1e-12) or np.any(np.asarray(xy) > hi + 1e-12):
        return None
    A = np.zeros((4, ns + nc)); A[0, :ns], A[0, ns:] = S[:, 0], -C[:, 0]; A[1, :ns], A[1, ns:] = S[:, 1], -C[:, 1]
    A[2, :ns] = 1.0; A[3, ns:] = 1.0
    r = _lp(-np.concatenate([S[:, 2], -C[:, 2]]), A, [float(xy[0]), float(xy[1]), 1.0, 1.0])
    return float(-r.fun) if r.status == 0 else None


def hull_top_at(support: np.ndarray, xy: Sequence[float]) -> Optional[float]:
    """Top surface z of conv(support) above xy (None outside its footprint)."""
    return column_top(support, np.zeros((1, 3)), xy)


def overlaps(a: np.ndarray, b: np.ndarray, margin: float = 0.0) -> bool:
    """conv(a) and conv(b) intersect (b lifted by `margin` is tested, i.e. margin>0 asks for at least that vertical gap
    when b is above a)."""
    A_ = np.asarray(a, float); B_ = np.asarray(b, float); B_ = B_ - np.array([0, 0, margin])
    if np.any(A_.min(0) > B_.max(0) + 1e-12) or np.any(B_.min(0) > A_.max(0) + 1e-12):
        return False
    na, nb = len(A_), len(B_)
    M = np.zeros((5, na + nb)); M[:3, :na] = A_.T; M[:3, na:] = -B_.T; M[3, :na] = 1; M[4, na:] = 1
    r = _lp(np.zeros(na + nb), M, [0, 0, 0, 1, 1])
    return r.status == 0


def hull_vertex_count(P: np.ndarray) -> Optional[int]:
    try:
        from scipy.spatial import ConvexHull
        return int(len(ConvexHull(np.asarray(P, float)).vertices))
    except Exception:
        return None


def object_points(obj_shapes: Sequence[Shape], yaw_deg: float = 0.0, scale: float = 1.0, quat_wxyz=None) -> List[np.ndarray]:
    """Object collider points relative to the prim origin in world orientation. `scale` is any EXTRA uniform scale
    applied on the prim (the D00864 size variants are baked into their files, scale=1)."""
    R = quat_wxyz_matrix(quat_wxyz) if quat_wxyz is not None else yaw_matrix(yaw_deg)
    return [(R @ (float(scale) * s.points).T).T for s in obj_shapes]


def plan_spawn(obj_shapes: Sequence[Shape], scene_shapes: Sequence[Shape], xy: Sequence[float], nominal_base_z: float,
               yaw_deg: float = 0.0, frame_base_z: float = 0.0, scale: float = 1.0, clearance: float = DEFAULT_CLEARANCE_M,
               max_raise: float = MAX_RAISE_M, max_drop: float = MAX_DROP_M, flat_tol: float = FLAT_TOL_M,
               bottom_band: float = BOTTOM_BAND_M, allow_overhang: bool = False, planar_tol: float = PLANAR_TOL_M,
               max_incline_deg: float = MAX_INCLINE_DEG, inclined_policy: Optional[str] = None) -> Dict:
    """Base height (pos[2] in the scene dict: prim origin z + frame_base_z) that leaves `clearance` between the object's
    lowest collider surface and the support under its footprint. Returns a JSON-able record; ok=False = invalid reset."""
    if not (CLEARANCE_RANGE_M[0] - 1e-12 <= clearance <= CLEARANCE_RANGE_M[1] + 1e-12):
        raise ValueError(f"clearance {clearance} outside the requested {CLEARANCE_RANGE_M} m")
    xy = [float(xy[0]), float(xy[1])]
    if inclined_policy is None:
        import os
        inclined_policy = os.environ.get(INCLINED_ENV, "highest_point").strip().lower()
    if inclined_policy not in ("highest_point", "reject"):
        raise ValueError(f"inclined_policy {inclined_policy!r}: expected 'highest_point' or 'reject'")
    rel = object_points(obj_shapes, yaw_deg, scale)
    allrel = np.vstack(rel); obj_min_z = float(allrel[:, 2].min())
    nominal_origin = float(nominal_base_z) - float(frame_base_z)
    rec = {"method": "convex Minkowski column top (LP) over object collider hulls x scene collider hulls",
           "xy": [round(v, 6) for v in xy], "yaw_deg": float(yaw_deg), "scale_extra": float(scale), "frame_base_z": float(frame_base_z),
           "clearance_m": float(clearance), "nominal_base_z": float(nominal_base_z),
           "object_collider_min_z_local_m": round(obj_min_z, 6), "n_object_shapes": len(obj_shapes), "n_scene_shapes": len(scene_shapes)}
    # per scene shape: required origin z (max over object hulls)
    req: Dict[str, float] = {}
    gate = nominal_origin + max_raise
    for sh in scene_shapes:
        best = None
        smin, smax = sh.points.min(0), sh.points.max(0)
        for C in rel:
            cmin, cmax = C.min(0), C.max(0)
            if smin[0] > xy[0] + cmax[0] or smax[0] < xy[0] + cmin[0] or smin[1] > xy[1] + cmax[1] or smax[1] < xy[1] + cmin[1]:
                continue
            t = column_top(sh.points, C, xy)
            if t is not None and (best is None or t > best):
                best = t
        if best is not None:
            req[sh.name] = best
    by = {s.name: s for s in scene_shapes}
    supports = {n: t for n, t in req.items() if t <= gate}
    above = {n: t for n, t in req.items() if t > gate}
    rec["candidate_supports"] = {n: round(t + frame_base_z, 6) for n, t in sorted(supports.items(), key=lambda kv: -kv[1])[:8]}
    if not supports:
        return {**rec, "ok": False, "reason": "no_support_under_footprint" if not above else "only_non_support_colliders_in_column",
                "non_support": sorted(above)[:12]}
    req_origin = max(supports.values())
    active = sorted(n for n, t in supports.items() if t >= req_origin - ACTIVE_TOL_M)
    origin_z = req_origin + clearance
    base_z = origin_z + frame_base_z
    legacy_gap = nominal_origin - req_origin
    rec.update({"required_origin_z_contact": round(req_origin, 6), "spawn_origin_z": round(origin_z, 6), "spawn_base_z": round(base_z, 6),
                "active_supports": active, "legacy_signed_gap_m": round(legacy_gap, 6),
                "legacy_signed_gap_note": "vertical signed clearance of the nominal (spec) spawn; negative = initial overlap depth along z",
                "spawn_signed_gap_m": round(origin_z - req_origin, 6), "delta_from_nominal_m": round(base_z - nominal_base_z, 6)})
    if base_z - nominal_base_z > max_raise + clearance or nominal_base_z - base_z > max_drop:
        return {**rec, "ok": False, "reason": "required_height_outside_bound", "bound_m": [-max_drop, max_raise]}
    # footprint: lowest object vertices, their support heights
    bottom = np.unique(np.round(allrel[allrel[:, 2] <= obj_min_z + bottom_band], 9), axis=0)
    if len(bottom) > 64:
        bottom = bottom[np.linspace(0, len(bottom) - 1, 64).round().astype(int)]
    sup_pts = [by[n].points for n in supports]
    tops, unsupported = [], 0
    for p in bottom:
        q = (xy[0] + p[0], xy[1] + p[1])
        hs = [h for h in (hull_top_at(P, q) for P in sup_pts) if h is not None and h <= req_origin + obj_min_z + 1e-5]
        if hs:
            tops.append(max(hs))
        else:
            unsupported += 1
    spread = (max(tops) - min(tops)) if tops else None
    rec.update({"footprint_points": int(len(bottom)), "footprint_unsupported": int(unsupported),
                "support_height_under_footprint": {"min": round(min(tops), 6), "max": round(max(tops), 6), "spread_m": round(spread, 6)} if tops else None})
    if unsupported and not allow_overhang:
        return {**rec, "ok": False, "reason": "footprint_overhangs_support"}
    if not tops:
        return {**rec, "ok": False, "reason": "no_support_under_footprint"}
    # support surface under the footprint: flat, inclined plane, or neither
    surface = {"class": "flat", "spread_m": round(spread, 6)}
    if spread > flat_tol:
        pts = []
        for p in bottom:
            q = (xy[0] + p[0], xy[1] + p[1])
            hs = [h for h in (hull_top_at(P, q) for P in sup_pts) if h is not None and h <= req_origin + obj_min_z + 1e-5]
            if hs:
                pts.append([q[0], q[1], max(hs)])
        pts = np.array(pts)
        A_ = np.c_[pts[:, :2], np.ones(len(pts))]; coef, *_ = np.linalg.lstsq(A_, pts[:, 2], rcond=None)
        resid = float(np.abs(A_ @ coef - pts[:, 2]).max())
        incl = math.degrees(math.atan(math.hypot(coef[0], coef[1])))
        downhill = (-np.array(coef[:2]) / (np.linalg.norm(coef[:2]) + 1e-15)).round(4).tolist()
        planar = resid <= planar_tol and incl <= max_incline_deg
        surface = {"class": "inclined_planar" if planar else "non_planar", "spread_m": round(spread, 6), "plane_residual_max_m": round(resid, 6),
                   "incline_deg": round(incl, 3), "downhill_dir_xy": downhill}
        rec["support_surface"] = surface
        if not planar:
            return {**rec, "ok": False, "reason": "support_not_planar_under_footprint", "planar_tol_m": planar_tol, "max_incline_deg": max_incline_deg}
        if inclined_policy != "highest_point":
            return {**rec, "ok": False, "reason": "support_inclined_under_footprint", "inclined_policy": inclined_policy}
        rec.update({"inclined_policy": inclined_policy,
                    "expected_rest_tilt_deg": round(incl, 3),
                    "gap_range_over_footprint_m": [round(clearance, 6), round(clearance + spread, 6)],
                    "inclined_note": "support is an inclined plane under the footprint: the clearance holds at its highest point; the "
                                     "upright cup touches there first and tips onto the plane (rest tilt ~ incline). Spawn height cannot "
                                     "make an inclined support flat; that is a support-collider property."})
    rec["support_surface"] = surface
    # final pose: nothing overlaps; supports keep >= clearance
    o = np.array([xy[0], xy[1], origin_z])
    hits = []
    for sh in scene_shapes:
        for C in rel:
            if overlaps(sh.points, C + o):
                hits.append(sh.name); break
    o_leg = np.array([xy[0], xy[1], nominal_origin])
    leg = [sh.name for sh in scene_shapes if sh.name not in supports and any(overlaps(sh.points, C + o_leg) for C in rel)]
    rec["legacy_pose_non_support_overlaps"] = sorted(leg)[:12]
    if hits:
        return {**rec, "ok": False, "reason": "overlap_at_spawn_pose", "overlapping": sorted(set(hits))[:12],
                "non_support": sorted(above)[:12],
                "note": "a non-support collider (lateral/overhead) overlaps the object at the intended xy; xy is not ours to change"}
    # offsets
    def rest(v):
        return PHYSX_DEFAULT_REST_OFFSET_M if v is None or not math.isfinite(v) else float(v)
    obj_rest = max(rest(s.rest_offset) for s in obj_shapes)
    pair_rest = max(obj_rest + rest(by[n].rest_offset) for n in active)
    co = [s.contact_offset for s in obj_shapes] + [by[n].contact_offset for n in active]
    approx = sorted(n for n in active if by[n].approximate)
    over_limit = {n: hull_vertex_count(by[n].points) for n in active}
    over_limit = {n: k for n, k in over_limit.items() if k is not None and k > by[n].hull_vertex_limit}
    rec.update({"ok": True, "solver_rest_separation_m": pair_rest,
                "rest_offset_source": "authored physxCollision:restOffset" if any(s.rest_offset is not None for s in list(obj_shapes) + [by[n] for n in active]) else "unauthored on object and active supports -> PhysX default 0.0",
                "contact_offsets_authored": [c for c in co if c is not None],
                "contact_offset_note": "unauthored contactOffset is chosen by PhysX at cook time; read the live value in simulation validation",
                "expected_drop_to_rest_m": round(origin_z - req_origin - pair_rest, 6),
                "rest_exceeds_clearance": bool(pair_rest > clearance),
                "approximate_active_supports": approx, "active_supports_over_hull_vertex_limit": over_limit})
    return rec


# ------------------------------------------------------------------------------------------------ USD extraction (pxr only)
def _attr(prim, name):
    a = prim.GetAttribute(name)
    if a and a.IsValid() and a.HasAuthoredValue():
        v = a.Get()
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) else None
    return None


def _shape_points_local(prim, ncyl: int = 48):
    from pxr import UsdGeom
    if prim.IsA(UsdGeom.Mesh):
        pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        return (np.array(pts, float) if pts is not None else np.zeros((0, 3))), "convexHull", False
    if prim.IsA(UsdGeom.Cube):
        s = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
        return np.array([[x, y, z] for x in (-s, s) for y in (-s, s) for z in (-s, s)]), "cube", False
    if prim.IsA(UsdGeom.Cylinder):
        g = UsdGeom.Cylinder(prim); r = float(g.GetRadiusAttr().Get()); h = float(g.GetHeightAttr().Get()) / 2; ax = str(g.GetAxisAttr().Get())
        a = np.linspace(0, 2 * math.pi, ncyl, endpoint=False); ring = np.stack([r * np.cos(a), r * np.sin(a)], 1)
        P = []
        for zz in (-h, h):
            for u, v in ring:
                P.append({"X": (zz, u, v), "Y": (u, zz, v), "Z": (u, v, zz)}[ax])
        return np.array(P, float) / math.cos(math.pi / ncyl), "cylinder_approx", True     # circumscribed polygon (conservative)
    return None, prim.GetTypeName(), True


def collision_shapes(stage, root_path: str, frame: str = "world", relative_to: Optional[str] = None,
                     translate: Optional[Sequence[float]] = None) -> List[Shape]:
    """Every enabled collider under root_path, points in world frame (or relative to prim `relative_to`), minus
    `translate` (e.g. the table offset to get station-frame points). Uses the stage's composed transforms (scale,
    references, xformOps), the same ones PhysX cooks from. Meshes must use the convexHull approximation; other
    approximations are reported as unsupported shapes (approximate=True, kind='<approx>')."""
    from pxr import Usd, UsdGeom, UsdPhysics
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    rel_m = None
    if relative_to is not None:
        rel_m = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(relative_to)).GetInverse()
    out: List[Shape] = []
    root = stage.GetPrimAtPath(root_path)
    for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        en = p.GetAttribute("physics:collisionEnabled")
        if en and en.IsValid() and en.Get() is False:
            continue
        P, kind, approx = _shape_points_local(p)
        if P is None or len(P) == 0:
            out.append(Shape(str(p.GetPath()), np.zeros((1, 3)), kind=f"unsupported:{kind}", approximate=True)); continue
        if p.IsA(UsdGeom.Mesh):
            ap = p.GetAttribute("physics:approximation"); ap = ap.Get() if ap and ap.IsValid() else "none"
            if ap not in ("convexHull",):
                kind = f"mesh:{ap}"; approx = True
        m = cache.GetLocalToWorldTransform(p)
        if rel_m is not None:
            m = m * rel_m
        M = np.array(m, float)                                  # row-vector convention: p' = [p 1] M
        W = np.hstack([P, np.ones((len(P), 1))]) @ M
        W = W[:, :3] / W[:, 3:4]
        if translate is not None:
            W = W - np.asarray(translate, float).reshape(1, 3)
        vl = _attr(p, "physxConvexHullCollision:hullVertexLimit")
        out.append(Shape(str(p.GetPath()), W, kind=kind, rest_offset=_attr(p, "physxCollision:restOffset"),
                         contact_offset=_attr(p, "physxCollision:contactOffset"),
                         hull_vertex_limit=int(vl) if vl else PHYSX_DEFAULT_HULL_VERTEX_LIMIT, approximate=approx))
    return out


_OBJ_CACHE: Dict[str, List[Shape]] = {}


def object_shapes_from_usd(usd_path: str, root: Optional[str] = None) -> List[Shape]:
    """Collider hulls of an object asset file in its default prim's frame (cached per file)."""
    key = f"{usd_path}::{root}"
    if key not in _OBJ_CACHE:
        from pxr import Usd
        st = Usd.Stage.Open(str(usd_path))
        rp = root or str(st.GetDefaultPrim().GetPath())
        _OBJ_CACHE[key] = collision_shapes(st, rp, relative_to=rp)
    return _OBJ_CACHE[key]


def near(shapes: Iterable[Shape], xy: Sequence[float], radius: float) -> List[Shape]:
    """Shapes whose xy bounding box comes within `radius` of xy (pre-filter)."""
    out = []
    for s in shapes:
        lo, hi = s.points[:, :2].min(0), s.points[:, :2].max(0)
        d = np.maximum(0.0, np.maximum(lo - np.asarray(xy), np.asarray(xy) - hi))
        if float(np.linalg.norm(d)) <= radius:
            out.append(s)
    return out


# ------------------------------------------------------------------------------------------------ scene-dict hook
def is_under_spout_cup(o: Dict, cup_place: Sequence[float], xy_tol: float = 0.012) -> bool:
    a = o.get("asset") or {}
    return (a.get("part") == "cup" and o.get("role") == "target" and abs(float(o["pos"][2]) - float(cup_place[2])) < 1e-6
            and float(np.linalg.norm(np.asarray(o["pos"][:2], float) - np.asarray(cup_place[:2], float))) <= xy_tol)


def mode() -> str:
    import os
    m = os.environ.get(MODE_ENV, "collider").strip().lower()
    if m not in ("collider", "legacy"):
        raise ValueError(f"{MODE_ENV}={m!r}: expected 'collider' or 'legacy'")
    return m


def apply_under_spout_spawn(sc: Dict, stage, machine_path: str, cup_place: Sequence[float], table_offset=(0.0, 0.0, 0.0),
                            clearance: float = DEFAULT_CLEARANCE_M, extra_scene_paths: Sequence[str] = ()) -> Optional[Dict]:
    """Call after fill/scale are final and BEFORE CoffeeStationTask.reset(sc). For an under-spout D00864 cup, replaces
    pos[2] (the spec drip-tray height) by the collider-derived base height; xy/yaw untouched. Station-frame geometry
    (table offset removed). Writes sc['spawn_height'] (ok=False => invalid reset: do not run the expert). Returns the
    record, or None when the scene has no under-spout cup. Legacy mode records the geometry but keeps pos."""
    tgt = next((o for o in sc.get("objects", []) if is_under_spout_cup(o, cup_place)), None)
    if tgt is None:
        return None
    m = mode()
    a = tgt["asset"]
    obj = object_shapes_from_usd(a["usd"])
    scene_shapes = collision_shapes(stage, machine_path, translate=table_offset)
    for p in extra_scene_paths:
        scene_shapes += collision_shapes(stage, p, translate=table_offset)
    scene_shapes = near(scene_shapes, tgt["pos"][:2], 0.08)
    rec = plan_spawn(obj, scene_shapes, tgt["pos"][:2], float(tgt["pos"][2]), yaw_deg=float(tgt.get("yaw_deg", 0.0)),
                     frame_base_z=float(a.get("frame_base_z", 0.0)), clearance=clearance)
    rec.update({"object": tgt["id"], "mode": m, "asset_usd": a["usd"], "asset_scale": a.get("scale", 1.0), "fill": a.get("fill"),
                "nominal_rule": "spec drip-tray top (coffee_station.MAGNIFICA drip_tray.height) = features.cup_place z",
                "frame": "station (table offset removed)"})
    if m == "collider" and rec.get("ok"):
        tgt["pos"] = [float(tgt["pos"][0]), float(tgt["pos"][1]), float(rec["spawn_base_z"])]
        tgt["zero_initial_velocity"] = True
    rec["applied_pos"] = [round(float(v), 6) for v in tgt["pos"]]
    sc["spawn_height"] = rec
    return rec


def zero_velocities(prim) -> None:
    """Author zero linear/angular velocity on a freshly reset rigid body (reset only; never during an episode)."""
    from pxr import Gf, Sdf
    for n in ("physics:velocity", "physics:angularVelocity"):
        a = prim.GetAttribute(n) or prim.CreateAttribute(n, Sdf.ValueTypeNames.Vector3f)
        if not a or not a.IsValid():
            a = prim.CreateAttribute(n, Sdf.ValueTypeNames.Vector3f)
        a.Set(Gf.Vec3f(0.0, 0.0, 0.0))



# ------------------------------------------------------------------------------------------------ fixture-cell helpers
def author_reset_pose(stage, path: str, local_pos: Sequence[float], yaw_deg: float = 0.0) -> None:
    """Author a reset pose on `path` in its PARENT's frame (env roots already carry the cell offset: never add it again)."""
    from pxr import UsdGeom, Gf
    prim = stage.GetPrimAtPath(path); xf = UsdGeom.Xformable(prim); xf.ClearXformOpOrder()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, local_pos)))
    h = math.radians(float(yaw_deg)) / 2
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(math.cos(h), 0.0, 0.0, math.sin(h)))


def world_position(stage, path: str) -> np.ndarray:
    from pxr import Usd, UsdGeom
    m = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(stage.GetPrimAtPath(path))
    return np.array(m.ExtractTranslation(), float)


def over_own_support(world_xyz: Sequence[float], support_shapes_world: Sequence[Shape], max_gap: float = 0.010) -> Dict:
    """Is a body's world origin in ITS cell's support column, within +-max_gap of the highest support top there?
    Signed: negative = origin below that top (e.g. the legacy spawn, which starts inside the drip-tray hull). Guards
    fixture cells against frame mistakes (a cell offset applied twice puts the body over another cell or nothing)."""
    p = np.asarray(world_xyz, float); best = None
    for s in support_shapes_world:
        t = hull_top_at(s.points, p[:2])
        if t is not None and abs(p[2] - t) <= max_gap and (best is None or t > best[1]):
            best = (s.name, t)
    return {"ok": best is not None, "support": best[0] if best else None,
            "height_above_support_m": round(float(p[2] - best[1]), 6) if best else None}


def physics_scene_report(stage, keep: str = "/World/physicsScene", fix: bool = True) -> Dict:
    """Deactivate every physics scene except `keep` (the D00154 SimReady file carries its own /World/physicsScene, which a
    reference brings in once per machine) and drop nested articulation roots below `keep`'s machines; return what was
    found and the active scene list (must be exactly [keep])."""
    from pxr import Usd, UsdPhysics
    stray = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene) and str(p.GetPath()) != keep]
    if fix:
        for p in stray:
            p.SetActive(False)
    active = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    return {"deactivated": [str(p.GetPath()) for p in stray] if fix else [], "active_scenes": active, "ok": active == [keep]}
