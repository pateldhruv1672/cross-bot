"""Versioned drip-tray SUPPORT collider for the D00154 espresso stand-in (simulation only).

Approved by Dhruv 2026-11-12 18:06 PT (cross-bot/state/decisionApprovals/2026-11-12-1806, item 1): "versioned flat-support
simulation collider; preserve the original asset and old evidence; rerun geometry/contact and cup-reliability gates;
label the task-distribution change; no hardware".

Problem (integration/cup-spawn-height, docs/assets/cup_spawn_height): the pinned D00154 plinth collider
part_00/Colliders/Collider_2 is ONE 331-vertex convex hull of a U-shaped plinth, so it bridges over the drip-tray recess:
its top under the cup is a 3.1 deg ramp 3-7 mm above the visible grate, and cups rest on it at ~4.2 deg.

flat_v1 (ENGINEERED SIMULATION APPROXIMATION; a TASK-DISTRIBUTION CHANGE versus "native"):
* the original asset FILE is never modified; changes are authored on the composed stage only;
* part_00 Collider_2 is disabled (physics:collisionEnabled=False) and replaced by convex pieces CLIPPED from its own hull,
  covering only the plinth outside the tray recess (behind / left / right / in front of the tray) and the plinth below
  the tray floor; every piece lies inside the original hull (obstacles and margins kept, never enlarged);
* part_01 colliders lying wholly inside the visible drip-grid footprint (grid slats, float indicator) are disabled;
  the tray rim/wall colliders are kept;
* one flat load-bearing slab is added: xy = visible drip-grid footprint, top = visible grid top (mesh_drip_grid max z),
  bottom = visible tray floor (mesh_drip_tray min z), physics material = the tray part's own material.
Every other collider of the machine is untouched. Mode "native" (default) changes nothing.
"""
from __future__ import annotations

import hashlib
import math
import os
from typing import Dict, List, Optional, Sequence

import numpy as np

VERSION = "flat_v1"
VERSION_V2 = "flat_v2"       # flat_v1 + the tray front rim made flush with the slab (see design()); Dhruv 2026-11-12 23:04 PT
MODES = ("native", VERSION, VERSION_V2)
MODE_ENV = "CROSSBOT_TRAY_SUPPORT"
LABEL = ("ENGINEERED SIMULATION APPROXIMATION / TASK-DISTRIBUTION CHANGE: D00154 drip-tray support replaced by a flat slab "
         "at the visible grate top (tray_support flat_v1); not the scanned/native collider; no hardware meaning")
PLINTH_HULL = "part_00/Colliders/Collider_2"
GRID_MESH = "part_01/mesh_drip_grid"
TRAY_MESH = "part_01/mesh_drip_tray"
TRAY_PART = "part_01"
PLINTH_MAT = "part_00/PhysicsMaterials/pm"
TRAY_MAT = "part_01/PhysicsMaterials/pm"
GROUP = "TraySupport_flat_v1"
LABEL_V2 = ("ENGINEERED SIMULATION APPROXIMATION / TASK-DISTRIBUTION CHANGE: D00154 drip-tray support replaced by a flat slab at the "
            "visible grate top AND the tray front rim lowered flush with it (tray_support flat_v2), so a 1.00x D00864 cup at the "
            "in-slot target rests level; not the scanned/native collider; no hardware meaning")


def group(version: str = VERSION) -> str:
    return f"TraySupport_{version}"


def label(version: str = VERSION) -> str:
    return LABEL_V2 if version == VERSION_V2 else LABEL
INSIDE_TOL_M = 0.001          # a part_01 collider is "inside the grid" if its xy box is within the grid box + 1 mm


def mode() -> str:
    m = os.environ.get(MODE_ENV, "native").strip().lower()
    if m not in MODES:
        raise ValueError(f"{MODE_ENV}={m!r}: expected one of {MODES}")
    return m


def clip_convex(P: np.ndarray, normal: Sequence[float], offset: float) -> Optional[np.ndarray]:
    """Vertices of conv(P) intersected with the halfspace {x : normal . x <= offset} (None if empty / degenerate)."""
    from scipy.spatial import ConvexHull
    P = np.asarray(P, float); n = np.asarray(normal, float); s = P @ n - offset
    if np.all(s <= 1e-12):
        return P[ConvexHull(P).vertices]
    if np.all(s >= -1e-12):
        return None
    h = ConvexHull(P); keep = [P[i] for i in h.vertices if s[i] <= 1e-12]
    edges = set()
    for tri in h.simplices:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[0], tri[2])):
            edges.add((min(a, b), max(a, b)))
    for a, b in edges:
        if (s[a] < -1e-12 and s[b] > 1e-12) or (s[a] > 1e-12 and s[b] < -1e-12):
            t = s[a] / (s[a] - s[b]); keep.append(P[a] + t * (P[b] - P[a]))
    Q = np.array(keep)
    if len(Q) < 4 or np.linalg.matrix_rank(Q - Q.mean(0), tol=1e-9) < 3:
        return None
    return Q[ConvexHull(Q).vertices]


def _points_in(stage, prim, frame_prim) -> np.ndarray:
    from pxr import Usd, UsdGeom
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    P = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
    M = np.array(cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(frame_prim).GetInverse(), float)
    W = np.c_[P, np.ones(len(P))] @ M
    return W[:, :3] / W[:, 3:4]


def _sha_points(P) -> str:
    return hashlib.sha256(np.round(np.asarray(P, float), 9).tobytes()).hexdigest()[:16]


def design(stage, body_path: str, version: str = VERSION) -> Dict:
    """flat_v1 / flat_v2 geometry from the composed (native) stage, in the Body frame. Pure: authors nothing.

    flat_v2 (requested by Dhruv 2026-11-12 23:04 PT: "the cup should not tilt or fall over"): measured with flat_v1, the
    1.00x D00864 cup (base radius 26.9 mm) at the reviewed in-slot target (outlet +14 mm out) reaches 8-12 mm past the grid
    front edge onto the tray front rim, whose colliders stand 1.0 mm above the slab: the cup rested at 1.1-1.2 deg and the
    empty cup, spawned 1.0 mm inside the rim, was thrown out on two tables (run tray1_flat_v1_rest_retrieve). flat_v2
    therefore lowers every tray/plinth collider part IN FRONT of the grid (y < grid front, overlapping the grid x range)
    to the slab top (clipped at z <= top: obstacles only shrink) and extends the slab forward to the visible tray front,
    so the support under the cup is one plane. Nothing is added outside the visible tray footprint."""
    from pxr import Usd, UsdPhysics
    mesh = body_path + "/EspressoMesh/"
    body = stage.GetPrimAtPath(body_path)
    grid = _points_in(stage, stage.GetPrimAtPath(mesh + GRID_MESH), body)
    tray = _points_in(stage, stage.GetPrimAtPath(mesh + TRAY_MESH), body)
    hull = _points_in(stage, stage.GetPrimAtPath(mesh + PLINTH_HULL), body)
    gx0, gy0 = grid[:, :2].min(0); gx1, gy1 = grid[:, :2].max(0)
    tx0, ty0 = tray[:, :2].min(0); tx1, ty1 = tray[:, :2].max(0)
    top = float(grid[:, 2].max()); floor = float(tray[:, 2].min())
    slab = np.array([[x, y, z] for x in (gx0, gx1) for y in (gy0, gy1) for z in (floor, top)], float)
    cuts = {"below_tray_floor": ([0, 0, 1], floor), "behind_tray": ([0, -1, 0], -ty1), "front_of_tray": ([0, 1, 0], ty0),
            "left_of_tray": ([1, 0, 0], tx0), "right_of_tray": ([-1, 0, 0], -tx1)}
    pieces = {}
    for name, (nrm, off) in cuts.items():
        Q = clip_convex(hull, nrm, off)
        if Q is not None:
            pieces[name] = Q
    removed = [PLINTH_HULL]
    tray_pieces = {}
    grid_cuts = {"below_tray_floor": ([0, 0, 1], floor), "front_of_grid": ([0, 1, 0], gy0), "behind_grid": ([0, -1, 0], -gy1),
                 "left_of_grid": ([1, 0, 0], gx0), "right_of_grid": ([-1, 0, 0], -gx1)}
    tray_part = stage.GetPrimAtPath(mesh + TRAY_PART)
    for p in Usd.PrimRange(tray_part):
        if not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        Q = _points_in(stage, p, body); lo, hi = Q.min(0), Q.max(0); rel = str(p.GetPath()).split("/EspressoMesh/")[-1]
        overlaps_grid = lo[0] < gx1 and hi[0] > gx0 and lo[1] < gy1 and hi[1] > gy0 and hi[2] > floor
        if not overlaps_grid:
            continue                                        # rim/wall wholly outside the grid footprint: kept as is
        removed.append(rel)
        inside = (lo[0] >= gx0 - INSIDE_TOL_M and hi[0] <= gx1 + INSIDE_TOL_M and lo[1] >= gy0 - INSIDE_TOL_M and hi[1] <= gy1 + INSIDE_TOL_M)
        if inside:
            continue                                        # grid slat / float indicator: replaced by the slab
        for cn, (nrm, off) in grid_cuts.items():            # straddles the grid edge: keep only its parts outside the grid
            C = clip_convex(Q, nrm, off)
            if C is not None:
                tray_pieces[f"{rel.split('/')[-1]}_{cn}"] = C
    flush = None
    if version == VERSION_V2:
        zcut = ([0, 0, 1], top); flush = {"lowered_pieces": [], "lowered_native": [], "zone": "y < grid front, x overlapping the grid, z > slab top"}

        def in_front_zone(lo, hi):
            return lo[1] < gy0 - 1e-9 and hi[0] > gx0 and lo[0] < gx1 and hi[2] > top + 1e-9

        def front_split(Q):
            """Q split at the grid front plane: (part behind it, unchanged; part in front of it lowered to the slab top)."""
            back = clip_convex(Q, [0, -1, 0], -gy0); front = clip_convex(Q, [0, 1, 0], gy0)
            if front is not None:
                front = clip_convex(front, *zcut)
            return back, front
        for store, pre in ((pieces, "plinth_"), (tray_pieces, "tray_")):
            for k in list(store):
                Q = store[k]
                if in_front_zone(Q.min(0), Q.max(0)):
                    back, front = front_split(Q); del store[k]; flush["lowered_pieces"].append(pre + k)
                    if back is not None:
                        store[k + "_behind_front"] = back
                    if front is not None:
                        store[k + "_flush"] = front
        for p in Usd.PrimRange(tray_part):                  # native tray colliders flat_v1 keeps (wholly outside the grid)
            if not p.HasAPI(UsdPhysics.CollisionAPI):
                continue
            rel = str(p.GetPath()).split("/EspressoMesh/")[-1]
            if rel in removed:
                continue
            Q = _points_in(stage, p, body)
            if in_front_zone(Q.min(0), Q.max(0)):
                back, front = front_split(Q); removed.append(rel); flush["lowered_native"].append(rel)
                if back is not None:
                    tray_pieces[f"{rel.split('/')[-1]}_behind_front"] = back
                if front is not None:
                    tray_pieces[f"{rel.split('/')[-1]}_flush"] = front
        fy0 = float(min(gy0, ty0))                          # slab extended forward to the visible tray front
        slab = np.array([[x, y, z] for x in (gx0, gx1) for y in (fy0, gy1) for z in (floor, top)], float)
        flush["slab_front_y"] = fy0; flush["grid_front_y"] = float(gy0)
    return {"version": version, "flush": flush, "frame": "machine Body (= build_magnifica asset frame: origin bottom centre, front -y)",
            "slab": {"points": slab, "top_z": top, "bottom_z": floor, "xy_min": [float(slab[:, 0].min()), float(slab[:, 1].min())], "xy_max": [float(gx1), float(gy1)],
                     "top_rule": "visible drip-grid mesh max z", "bottom_rule": "visible drip-tray mesh min z", "xy_rule": "visible drip-grid xy extent"},
            "tray_xy": {"min": [float(tx0), float(ty0)], "max": [float(tx1), float(ty1)], "rule": "visible drip-tray mesh xy extent (recess cut)"},
            "plinth_pieces": pieces, "tray_pieces": tray_pieces, "plinth_hull_points": hull, "removed": removed}


def apply(stage, body_path: str, version: str = VERSION) -> Dict:
    """Author flat_v1 on the composed stage (never the asset file). Returns the JSON-able record."""
    if version not in (VERSION, VERSION_V2):
        raise ValueError(f"unknown tray support version {version!r}")
    GROUP, LABEL = group(version), label(version)           # local: prim group and label of this version
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
    from scipy.spatial import ConvexHull
    d = design(stage, body_path, version); mesh = body_path + "/EspressoMesh/"
    for rel in d["removed"]:
        p = stage.GetPrimAtPath(mesh + rel)
        UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr().Set(False)
    grp = UsdGeom.Xform.Define(stage, f"{body_path}/{GROUP}")
    grp.GetPrim().SetCustomDataByKey("crossbot:label", LABEL)

    def mk(name, P, mat_rel):
        h = ConvexHull(P); m = UsdGeom.Mesh.Define(stage, f"{body_path}/{GROUP}/{name}")
        m.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in P])
        m.CreateFaceVertexCountsAttr([3] * len(h.simplices)); m.CreateFaceVertexIndicesAttr([int(i) for t in h.simplices for i in t])
        UsdGeom.Imageable(m).MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(m.GetPrim()); UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
        mat = UsdShade.Material(stage.GetPrimAtPath(mesh + mat_rel))
        if mat:
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
        m.GetPrim().SetCustomDataByKey("crossbot:tray_support", version)
        return {"path": f"{GROUP}/{name}", "vertices": int(len(P)), "points_sha": _sha_points(P), "physics_material": mat_rel if mat else None,
                "bbox_min": np.round(P.min(0), 6).tolist(), "bbox_max": np.round(P.max(0), 6).tolist()}
    added = [mk("slab", d["slab"]["points"], TRAY_MAT)]
    for k, Q in d["plinth_pieces"].items():
        added.append(mk(f"plinth_{k}", Q, PLINTH_MAT))
    for k, Q in d["tray_pieces"].items():
        added.append(mk(f"tray_{k}", Q, TRAY_MAT))
    rec = {"version": version, "label": LABEL, "flush": d.get("flush"), "removed": d["removed"], "added": added,
           "slab": {k: v for k, v in d["slab"].items() if k != "points"}, "tray_xy": d["tray_xy"],
           "plinth_hull_points_sha": _sha_points(d["plinth_hull_points"]), "asset_file_modified": False}
    stage.GetPrimAtPath(body_path).SetCustomDataByKey("crossbot:tray_support", version)
    return rec


def apply_mode(stage, body_path: str) -> Dict:
    """Called by coffee_station.build_magnifica after the D00154 reference. native: no change, returns the mode record."""
    m = mode()
    if m == "native":
        return {"version": "native", "label": "pinned D00154 SimReady colliders (baseline)"}
    return apply(stage, body_path, m)
