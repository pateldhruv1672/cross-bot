"""Label-free outlet (spout tip) detector CANDIDATES for the coffee machine. Deployable inputs only: RGB, aligned
depth, intrinsics, the capture-time camera pose (robot kinematics) and SAM 3 outputs. No layout, USD or privileged pose.

None of these is selected or validated here. Selection happens on a TRAINING viewpoint set and validation on a
disjoint, pre-registered HELD-OUT set (tools/perception/eval_outlet_candidates.py). Phase A frames (2026-11-12) are
spent held-out evidence and must not be used to tune or select anything in this module.

  C0_base      whole image, prompts "coffee spout" | "coffee outlet" (the v3 baseline)
  C1_prompts   whole image, spout-specific prompts
  C2_roi_crop  SAM 3 "portafilter" ROI -> crop/upscale -> SAM 3 spout prompts on the crop -> masks mapped back
  C3_roi_tip   SAM 3 "portafilter" ROI mask + depth: the lowest compact cluster of the ROI (gravity from the measured
               camera pose) is the spout tip; its pixels become the mask

Every candidate yields dicts {concept, score, mask(full image bool), source}; the caller turns them into poses with
manip.estimate_pose(..., "surface_point") and must gate them with target_gate. Readiness stays OFF regardless.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

C0_PROMPTS = ("coffee spout", "coffee outlet")
C1_PROMPTS = ("portafilter spout", "spout", "coffee spout tip", "metal nozzle")
ROI_PROMPTS = ("portafilter",)
CROP_PROMPTS = ("spout", "portafilter spout", "nozzle")
WHOLE_IMAGE_PROMPTS = C0_PROMPTS + C1_PROMPTS + ROI_PROMPTS + ("black handle", "handle", "coffee machine handle")
HANDLE_PROMPTS = ("black handle", "handle", "coffee machine handle")
HANDLE_CROP_PROMPTS = ("metal tip",)
HANDLE_CROP_EXPAND = 2.5
CANDIDATES = ("C0_base", "C1_prompts", "C2_roi_crop", "C3_roi_tip", "C6_handle_crop", "C7_handle_crop_tip", "C8_twin_tip",
              "C9_twin_tip_zoff")
TWIN_Z_OFFSET_M = -0.0061  # run-1 TRAINING fit: median (twin midpoint z - outlet z) = +6.1 mm over 31 visible training frames
                           # (tip-surface centroid sits above the opening); gravity frame only, no x/y correction
# Twin-tip rule (double-spout portafilter class prior): two tip masks whose robust 3D centroids are 12-30 mm apart
# horizontally and within 6 mm in height; the outlet is their midpoint (union mask). Developed on run-1 training
# frames, where SAM 3 segments the two tips separately (~20 mm apart) and a single tip sits ~10 mm off the outlet.
TWIN_SEP_M = (0.012, 0.030)
TWIN_DZ_M = 0.006
TWIN_MIN_PTS = 15
TWIN_AMBIG_M = 0.010
# r3 additions (developed on run-1 TRAINING frames only; see docs): SAM 3 finds the black portafilter handle in every
# visible training frame but never a basket/portafilter mask; "metal tip" on an upscaled crop around the handle masks
# lands on the spout tips in about half the visible training frames. C7 keeps only the lowest compact cluster.

# Pre-registered constants (set before any capture with a visible outlet was inspected; not tuned).
ROI_EXPAND = 1.6          # crop = ROI box scaled about its centre
CROP_MIN_SIDE = 480       # upscale the crop so its short side is at least this
TIP_BAND_M = 0.008        # tip cluster = ROI points within this height of the lowest ROI point
TIP_MIN_PTS = 20
TIP_MAX_SPREAD_M = 0.05   # a tip cluster wider than this is not a spout tip (e.g. a flat bottom seen edge-on)


def box_of(mask: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def roi_crop_box(mask: np.ndarray, expand: float = ROI_EXPAND, min_px: int = 64) -> Tuple[int, int, int, int]:
    H, W = mask.shape
    x0, y0, x1, y1 = box_of(mask)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hw, hh = max((x1 - x0) * expand, min_px) / 2, max((y1 - y0) * expand, min_px) / 2
    return (int(max(0, np.floor(cx - hw))), int(max(0, np.floor(cy - hh))),
            int(min(W, np.ceil(cx + hw))), int(min(H, np.ceil(cy + hh))))


def crop_upscale(rgb: np.ndarray, box, min_side: int = CROP_MIN_SIDE) -> Tuple[np.ndarray, float]:
    x0, y0, x1, y1 = box
    c = rgb[y0:y1, x0:x1, :3]
    s = max(1.0, min_side / max(1, min(c.shape[:2])))
    if s == 1.0:
        return np.ascontiguousarray(c), 1.0
    h, w = int(round(c.shape[0] * s)), int(round(c.shape[1] * s))
    yi = np.minimum((np.arange(h) / s).astype(int), c.shape[0] - 1)
    xi = np.minimum((np.arange(w) / s).astype(int), c.shape[1] - 1)
    return np.ascontiguousarray(c[yi][:, xi]), s


def uncrop_mask(mask_crop: np.ndarray, box, scale: float, shape) -> np.ndarray:
    """Crop-space mask (possibly upscaled) -> full-image mask. A full pixel is set if its crop-space centre is set."""
    x0, y0, x1, y1 = box
    out = np.zeros(shape, bool)
    ys = np.minimum(((np.arange(y1 - y0) + 0.5) * scale).astype(int), mask_crop.shape[0] - 1)
    xs = np.minimum(((np.arange(x1 - x0) + 0.5) * scale).astype(int), mask_crop.shape[1] - 1)
    out[y0:y1, x0:x1] = mask_crop[ys][:, xs]
    return out


def backproject(frame, mask: np.ndarray):
    """World points of valid-depth mask pixels using the frame's measured camera pose. Returns (P (n,3), uv (n,2))."""
    K = frame.intrinsics; z = frame.depth_m
    vs, us = np.nonzero(mask & np.isfinite(z) & (z > 0))
    d = z[vs, us].astype(float)
    Xc = np.c_[(us - K.cx) / K.fx * d, (vs - K.cy) / K.fy * d, d]
    T = np.asarray(frame.T_map_optical, float)
    return Xc @ T[:3, :3].T + T[:3, 3], np.c_[us, vs]


def tip_mask_from_roi(frame, roi: np.ndarray, band: float = TIP_BAND_M, min_pts: int = TIP_MIN_PTS,
                      max_spread: float = TIP_MAX_SPREAD_M) -> Tuple[np.ndarray, Dict[str, Any]]:
    P, uv = backproject(frame, roi)
    info: Dict[str, Any] = {"n_roi_pts": int(len(P))}
    out = np.zeros(roi.shape, bool)
    if len(P) < min_pts:
        info["reason"] = "too_few_roi_points"; return out, info
    zmin = float(np.percentile(P[:, 2], 1.0))            # robust lowest point (1st percentile, not a single pixel)
    sel = P[:, 2] <= zmin + band
    info.update({"z_min": round(zmin, 4), "n_tip_pts": int(sel.sum())})
    if sel.sum() < min_pts:
        info["reason"] = "tip_cluster_too_small"; return out, info
    spread = float(np.max(np.ptp(P[sel, :2], axis=0)))
    info["tip_spread_m"] = round(spread, 4)
    if spread > max_spread:
        info["reason"] = "tip_cluster_too_wide"; return out, info
    out[uv[sel, 1], uv[sel, 0]] = True
    info["reason"] = "ok"
    return out, info


def whole_image(dets: Sequence[Dict[str, Any]], prompts: Sequence[str], source: str) -> List[Dict[str, Any]]:
    return [dict(d, source=source) for d in sorted((d for d in dets if d["concept"] in prompts), key=lambda d: -d["score"])]


def twin_tip(frame, cands: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Pair two tip masks into one outlet candidate (union mask). Refuses (returns []) without a pair, or when
    qualifying pairs disagree by more than TWIN_AMBIG_M (ambiguous)."""
    cen = []
    for k, d in enumerate(cands):
        P, _ = backproject(frame, d["mask"])
        if len(P) >= TWIN_MIN_PTS:
            cen.append((k, np.median(P, 0)))
    pairs = []
    for a in range(len(cen)):
        for b in range(a + 1, len(cen)):
            (ka, pa), (kb, pb) = cen[a], cen[b]
            sep = float(np.linalg.norm((pa - pb)[:2])); dz = abs(float(pa[2] - pb[2]))
            if TWIN_SEP_M[0] <= sep <= TWIN_SEP_M[1] and dz <= TWIN_DZ_M:
                pairs.append((cands[ka]["score"] + cands[kb]["score"], ka, kb, (pa + pb) / 2, sep, dz))
    if not pairs:
        return []
    pairs.sort(key=lambda t: -t[0])
    mids = np.array([p[3] for p in pairs])
    if float(np.max(np.linalg.norm(mids - mids[0], axis=1))) > TWIN_AMBIG_M:
        return []
    s, ka, kb, mid, sep, dz = pairs[0]
    return [{"concept": "twin_tip", "score": s / 2, "mask": cands[ka]["mask"] | cands[kb]["mask"], "source": "C8_twin_tip",
             "position_world": [float(x) for x in mid], "pair_masks": (cands[ka]["mask"], cands[kb]["mask"]),
             "twin": {"sep_m": round(sep, 4), "dz_m": round(dz, 4), "n_pairs": len(pairs)}}]


def handle_roi_box(dets: Sequence[Dict[str, Any]], expand: float = HANDLE_CROP_EXPAND):
    """Crop box around the UNION of all handle-prompt masks (label-free), or None."""
    hs = [d for d in dets if d["concept"] in HANDLE_PROMPTS]
    if not hs:
        return None
    m = np.zeros_like(hs[0]["mask"])
    for d in hs:
        m |= d["mask"]
    return roi_crop_box(m, expand=expand)


def candidate_masks(name: str, frame, dets: Sequence[Dict[str, Any]],
                    crop_dets: Callable[[Tuple[int, int, int, int]], Sequence[Dict[str, Any]]] = None,
                    handle_crop_dets: Callable[[Tuple[int, int, int, int]], Sequence[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """Candidate masks for one frame, best first. `dets`: whole-image SAM 3 detections (full-image masks) for
    WHOLE_IMAGE_PROMPTS. `crop_dets(box)`: SAM 3 on the crop for CROP_PROMPTS, masks already in full-image coordinates."""
    if name == "C0_base":
        return whole_image(dets, C0_PROMPTS, name)
    if name == "C1_prompts":
        return whole_image(dets, C1_PROMPTS, name)
    if name in ("C6_handle_crop", "C7_handle_crop_tip", "C8_twin_tip", "C9_twin_tip_zoff"):
        box = handle_roi_box(dets)
        if box is None or handle_crop_dets is None:
            return []
        cand = [dict(d, source=name, roi_box=box) for d in sorted(handle_crop_dets(box), key=lambda d: -d["score"])
                if d["concept"] in HANDLE_CROP_PROMPTS]
        if name == "C6_handle_crop":
            return cand
        if name == "C8_twin_tip":
            return twin_tip(frame, cand[:6])
        if name == "C9_twin_tip_zoff":
            out = twin_tip(frame, cand[:6])
            for d in out:
                d["position_world"] = [d["position_world"][0], d["position_world"][1], d["position_world"][2] + TWIN_Z_OFFSET_M]
                d["source"] = name
            return out
        out = []
        for d in cand:
            m, info = tip_mask_from_roi(frame, d["mask"])
            if m.any():
                out.append(dict(d, mask=m, tip=info))
        return out
    rois = whole_image(dets, ROI_PROMPTS, "roi")
    if not rois:
        return []
    roi = rois[0]                                         # top-scoring portafilter only; no label-based choice
    if name == "C2_roi_crop":
        if crop_dets is None:
            return []
        box = roi_crop_box(roi["mask"])
        return [dict(d, source=name, roi_box=box) for d in sorted(crop_dets(box), key=lambda d: -d["score"])]
    if name == "C3_roi_tip":
        m, info = tip_mask_from_roi(frame, roi["mask"])
        return [{"concept": "portafilter_tip", "score": roi["score"], "mask": m, "source": name, "tip": info}] if m.any() else []
    raise ValueError(name)
