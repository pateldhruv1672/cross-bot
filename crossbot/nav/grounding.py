"""Open-language grounding (MessyNav Sec. 4.3, App. B.4): VLM pointing in the image, then depth back-projection to
the world frame with the camera intrinsics and the render/capture-time camera pose (our D435i data contract)."""
from __future__ import annotations
import json
from typing import Dict, List, Optional
import numpy as np

POINT_PROMPT = ('Point to the {q}. The {q} may have gaps or be partially occluded. Make sure your point is on a visible part of the {q}. '
                'The answer should follow the json format: {{"points": [{{"point": [y, x], "label": "<label>"}}]}}. The points are in [y, x] format normalized to 0-1000.')


def point(vlm, query: str, image_path: str) -> Optional[List[float]]:
    out = vlm.json(POINT_PROMPT.format(q=query), images=[image_path], kind="point")
    pts = out.get("points") or []
    return pts[0]["point"] if pts else None


def deproject(point_yx_1000, depth_mm: np.ndarray, K: Dict[str, float], T_world_cam: np.ndarray, win: int = 3) -> Optional[np.ndarray]:
    """Median valid depth in a small window around the point; optical frame (+Z forward, +Y down) -> world."""
    H, W = depth_mm.shape
    v = int(round(point_yx_1000[0] / 1000 * (H - 1))); u = int(round(point_yx_1000[1] / 1000 * (W - 1)))
    patch = depth_mm[max(0, v - win):v + win + 1, max(0, u - win):u + win + 1]
    vals = patch[patch > 0]
    if vals.size == 0:
        return None
    z = float(np.median(vals)) * 1e-3
    p = np.array([(u - K["cx"]) * z / K["fx"], (v - K["cy"]) * z / K["fy"], z, 1.0])
    return (np.asarray(T_world_cam) @ p)[:3]
