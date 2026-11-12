"""Can a camera frame confirm or deny an object's presence at a remembered map position?"""
from __future__ import annotations

import numpy as np

from .geometry import project
from .types import RGBDFrame

VISIBLE_CLEAR = "visible_clear"    # in view, in range, line of sight to the point is free (depth reaches it)
OCCLUDED = "occluded"              # something closer than the point covers it
OUT_OF_VIEW = "out_of_view"
NO_DEPTH = "no_depth"              # depth invalid around the projection (cannot decide)
OUT_OF_RANGE = "out_of_range"


def visibility(frame: RGBDFrame, p_map, *, margin_px: int = 12, win: int = 4, occl_tol_m: float = 0.05,
               rel_tol: float = 0.03) -> dict:
    K = frame.intrinsics
    u, v, z = project(frame.T_map_optical, K, p_map)
    rec = {"u": u, "v": v, "z": z}
    if not np.isfinite(u) or z <= 0 or u < margin_px or v < margin_px or u > K.width - 1 - margin_px or v > K.height - 1 - margin_px:
        rec["status"] = OUT_OF_VIEW; return rec
    dm = frame.depth_model
    if z < dm.min_m or z > dm.max_m:
        rec["status"] = OUT_OF_RANGE; return rec
    if frame.depth_m is None:
        rec["status"] = NO_DEPTH; return rec
    ui, vi = int(round(u)), int(round(v))
    patch = frame.depth_m[max(0, vi - win):vi + win + 1, max(0, ui - win):ui + win + 1].astype(float)
    good = patch[np.isfinite(patch) & (patch > 0)]
    if good.size < 0.3 * patch.size:
        rec["status"] = NO_DEPTH; return rec
    d = float(np.median(good)); rec["observed_depth_m"] = d
    tol = occl_tol_m + rel_tol * z
    rec["status"] = OCCLUDED if d < z - tol else VISIBLE_CLEAR
    return rec
