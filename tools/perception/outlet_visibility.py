"""Eval-only outlet visibility, definition v4 ("tip_surface"): PRIVILEGED evaluation labels, never detector inputs.

Why (stated openly): the v3 definition samples the outlet POINT (portafilter bbox centre at the mesh bottom) plus a
ring around it. That point lies in free air between and below the two spout tips, so its 'depth agreement' is decided
by whatever surface happens to be behind or in front of empty space. This revision was MOTIVATED by the two outlet-v3
run-1 held-out negatives (frames 96, 185) that were labelled 'occluded' while both tips were in view; run-1 is therefore
NOT evidence for this definition. Its justification is geometric (asset mesh) and is checked on TRAINING frames only.

Definition: the two spout tips' surface samples (asset mesh vertices within 10 mm of the portafilter bottom, scaled like
coffee_station.MESH_SOURCE; docs/assets/perception/outlet_v4/tip_geometry.json) are projected into the frame and
checked against the recorded aligned depth (agreement within TOL_M). A tip is visible with >= MIN_VIS agreeing samples.
  visible        both tips visible and the outlet point inside the image (margin)
  partial        exactly one tip visible, or some agreeing samples but < MIN_VIS on a tip   (ambiguous)
  cut_by_border  outlet point outside the image margin but some tip samples in view           (ambiguous)
  out_of_view    no tip sample in the image                                                    (negative)
  occluded       samples in view, none agreeing, nearer-surface samples >= invalid-depth ones (negative)
  occluded_near  samples in view, invalid depth dominates, outlet beyond min-Z + 1 cm         (negative)
  below_min_range otherwise                                                                    (ambiguous)
The scored point is unchanged (station 'spout' feature, 10 mm criterion).
"""
from __future__ import annotations
import json, math
from pathlib import Path
from typing import Any, Dict

import numpy as np

SCHEMA = "crossbot-perception/outlet-visibility-v4-tip-surface"
TOL_M = 0.005     # < tip depth 7.3 mm (scaled mesh) so rear tip surfaces do not count as seen; training categories identical at 3/5/10 mm
MIN_VIS = 3
MARGIN_PX = 4
GEOMETRY = Path(__file__).resolve().parents[2] / "docs" / "assets" / "perception" / "outlet_v4" / "tip_geometry.json"


def machine_axes(facing_deg: float):
    yaw = math.radians(facing_deg)
    f = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    r = np.array([math.cos(yaw - math.pi / 2), math.sin(yaw - math.pi / 2), 0.0])
    return f, r


def tip_samples_world(outlet_point, facing_deg: float, geometry: Dict[str, Any]):
    """World points per tip: local (x right, y back, z up) -> world = outlet - r*x - f*y + z*up (coffee_station convention)."""
    f, r = machine_axes(facing_deg)
    o = np.asarray(outlet_point, float); out = {}
    for k, t in geometry["tips"].items():
        L = np.asarray(t["points"], float)
        out[k] = o + np.outer(-L[:, 0], r) + np.outer(-L[:, 1], f) + np.outer(L[:, 2], [0, 0, 1.0])
    return out


def load_geometry(path=GEOMETRY):
    return json.load(open(path))


def _project(T_wo, K, X):
    Tc = np.linalg.inv(np.asarray(T_wo, float))
    p = Tc[:3, :3] @ np.asarray(X, float) + Tc[:3, 3]
    if p[2] <= 1e-6:
        return None, p[2]
    return (K.fx * p[0] / p[2] + K.cx, K.fy * p[1] / p[2] + K.cy), p[2]


def visibility_tip_surface(frame, outlet_point, tips_world, tol=TOL_M, min_vis=MIN_VIS, margin=MARGIN_PX) -> Dict[str, Any]:
    z = frame.depth_m; K = frame.intrinsics; T = frame.T_map_optical
    per = {}
    for k, pts in tips_world.items():
        n_in = n_vis = occl = inval = 0
        for X in pts:
            uv, zc = _project(T, K, X)
            if uv is None or not (margin <= uv[0] < K.width - margin and margin <= uv[1] < K.height - margin):
                continue
            n_in += 1
            d = float(z[int(uv[1]), int(uv[0])])
            if not np.isfinite(d) or d <= 0:
                inval += 1
            elif abs(d - zc) <= tol:
                n_vis += 1
            elif d < zc - tol:
                occl += 1
        per[k] = {"n_in": n_in, "n_visible": n_vis, "n_occluded": occl, "n_invalid": inval, "visible": n_vis >= min_vis}
    uv, zc = _project(T, K, outlet_point)
    in_img = uv is not None and margin <= uv[0] < K.width - margin and margin <= uv[1] < K.height - margin
    n_in = sum(p["n_in"] for p in per.values()); n_vis = sum(p["n_visible"] for p in per.values())
    occl = sum(p["n_occluded"] for p in per.values()); inval = sum(p["n_invalid"] for p in per.values())
    vis_tips = sum(p["visible"] for p in per.values())
    if n_in == 0:
        state = "out_of_view"
    elif not in_img:
        state = "cut_by_border"
    elif vis_tips == len(per):
        state = "visible"
    elif n_vis > 0:
        state = "partial"
    elif occl >= inval:
        state = "occluded"
    elif zc > frame.depth_model.min_m + 0.01:
        state = "occluded_near"
    else:
        state = "below_min_range"
    return {"state": state, "definition": SCHEMA, "tips": per, "range_m": float(zc) if zc is not None else None}
