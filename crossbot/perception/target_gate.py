"""Fail-closed support gate for manipulation targets that are small surface features (coffee outlet, buttons).

A pose-v1 observation says WHERE a mask's depth points are; it does not say the mask is the requested feature or that
the feature is actually seen. Without this gate the v3 final-station evaluation accepted 73/270 "spout" poses on an
outlet that was never visible (machine body, portafilter, unrelated objects). The gate refuses a target unless the
MEASURED image/depth evidence supports it:

  * no_pose / too_few_points        estimator failed or too little valid depth
  * insufficient_valid_depth        < min_valid_depth_frac of mask pixels carry valid depth (e.g. occluder inside min-Z)
  * cut_by_image_border             mask touches the image border (extent and centre unobservable)
  * occluded_boundary               > max_occluded_boundary_frac of the mask boundary has nearer depth just outside it
  * extent_too_large / too_small    robust in-surface extent outside the concept's physical size bounds
  * faces_up                        surface normal points up although the concept only faces sideways/down (outlet)
  * uncertain                       position 1-sigma norm above max_sigma_m

Inputs are the frame (RGB-D, K, capture-time transform), the mask and the observation only. Concept size bounds are
physical properties of the concept class (an outlet is a few cm across; a button cap cannot exceed the button pitch),
never a layout pose or a privileged target. Missing evidence refuses; nothing here substitutes a target.

SCOPE / LIMITS (independent review 2026-11-12):
  * This is an EVIDENCE-QUALITY gate, not an outlet/button IDENTITY check. Any small, well-measured, unoccluded,
    sideways- or downward-facing patch that SAM 3 labels "spout" passes (e.g. a knob or a handle end seen from the side);
    specificity comes only from the SAM 3 prompt plus the size band. A passing GateDecision is therefore never an
    actionable target: actionable_target() refuses while TARGET_READINESS is off.
  * The thresholds (extent bands, occluded-boundary 0.15, border 0, sigma 10 mm, normal_up 0.5) were introduced AFTER
    the v3 result (73/270 false spout accepts) and evaluated on the same capture: they are in-sample until a held-out
    capture with true-visible outlets (v3 plan Phase A) passes. They must not be re-tuned on the v3 negatives.
  * The 4-45 mm outlet band is a class prior; it has not been checked against the station's outlet geometry.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .geometry import backproject, erode, transform_points
from .types import RGBDFrame

GATE_SCHEMA = "crossbot-perception/target-gate-v1"


@dataclass(frozen=True)
class GateSpec:
    concept_class: str
    max_extent_m: float                      # robust (p2-p98) largest in-surface extent
    min_extent_m: float = 0.0
    min_valid_depth_frac: float = 0.6
    max_occluded_boundary_frac: float = 0.15
    max_border_px: int = 0
    max_sigma_m: float = 0.010
    max_normal_up: Optional[float] = None    # refuse when normal . up exceeds this (None = no orientation prior)
    min_points: int = 30
    rationale: str = ""


# Concept-class bounds (physical rationale below). Introduced after inspecting v3 failures; in-sample until held-out.
GATE_SPECS: Dict[str, GateSpec] = {
    "outlet": GateSpec("outlet", max_extent_m=0.045, min_extent_m=0.004, max_normal_up=0.5,
                       rationale="a coffee outlet/spout tip is a few cm across and opens downward; it can be seen from "
                                 "the side or from below, never as an upward-facing surface"),
    "button": GateSpec("button", max_extent_m=0.026, min_extent_m=0.004,
                       rationale="a button cap cannot be wider than the button pitch (25.6 mm on the station panel)"),
}
CONCEPT_CLASS = {"spout": "outlet", "coffee spout": "outlet", "coffee outlet": "outlet", "outlet": "outlet",
                 "button": "button", "coffee machine button": "button"}


@dataclass(frozen=True)
class GateDecision:
    accepted: bool
    concept_class: str
    reasons: Tuple[str, ...]
    measures: Tuple[Tuple[str, Any], ...] = ()
    schema: str = GATE_SCHEMA

    def to_record(self) -> Dict[str, Any]:
        return {"schema": self.schema, "accepted": self.accepted, "concept_class": self.concept_class,
                "reasons": list(self.reasons), "measures": dict(self.measures)}


def _boundary(m):
    return m & ~erode(m, 1)


def mask_measures(frame: RGBDFrame, mask: np.ndarray, border_px: int = 3, reach_px: int = 4, nearer_m: float = 0.02):
    """Label-free image/depth evidence for one mask."""
    m = np.asarray(mask, bool); H, W = m.shape
    z = np.nan_to_num(np.asarray(frame.depth_m, float), nan=0.0, posinf=0.0)
    dm = frame.depth_model
    valid = (z >= dm.min_m) & (z <= dm.max_m)
    n_mask = int(m.sum())
    edge = _boundary(m); n_edge = int(edge.sum())
    border = np.zeros_like(m); border[:border_px] = border[-border_px:] = True; border[:, :border_px] = border[:, -border_px:] = True
    occl = np.zeros_like(m)
    for dy, dx in ((0, reach_px), (0, -reach_px), (reach_px, 0), (-reach_px, 0)):
        sh_m = np.roll(np.roll(m, dy, 0), dx, 1); sh_z = np.roll(np.roll(z, dy, 0), dx, 1); sh_v = np.roll(np.roll(valid, dy, 0), dx, 1)
        # nearer valid depth just outside, OR invalid depth outside while the target itself is measured (an occluder
        # closer than min-Z reads as invalid on a D435i)
        occl |= edge & ~sh_m & valid & ((sh_v & (sh_z < z - nearer_m)) | (~sh_v & (sh_z == 0) & (z > dm.min_m + 0.05)))
    occl &= ~border
    pts, _, _ = backproject(z, frame.intrinsics, erode(m, 1) & valid, dm)
    P = transform_points(frame.T_map_optical, pts) if len(pts) else np.zeros((0, 3))
    ext = (0.0, 0.0)
    if len(P) >= 5:
        c = np.median(P, 0); w, V = np.linalg.eigh(np.cov((P - c).T) + np.eye(3) * 1e-12)
        q = (P - c) @ V[:, ::-1][:, :2]
        ext = tuple(float(np.percentile(q[:, k], 98) - np.percentile(q[:, k], 2)) for k in range(2))
    return {"mask_px": n_mask, "valid_depth_frac": round(float((m & valid).sum()) / max(n_mask, 1), 3),
            "boundary_px": n_edge, "occluded_boundary_frac": round(float(occl.sum()) / max(n_edge, 1), 3),
            "border_px": int((edge & border).sum()), "extent_m": [round(e, 4) for e in ext], "n_points": int(len(P))}


def gate_target(frame: RGBDFrame, mask: np.ndarray, obs, spec: GateSpec, up=(0.0, 0.0, 1.0)) -> GateDecision:
    """Refuse unless measured evidence supports the target. obs may be None (estimation failed) -> refused."""
    meas = mask_measures(frame, mask)
    reasons = []
    if obs is None:
        reasons.append("no_pose")
    if meas["n_points"] < spec.min_points:
        reasons.append("too_few_points")
    if meas["valid_depth_frac"] < spec.min_valid_depth_frac:
        reasons.append("insufficient_valid_depth")
    if meas["border_px"] > spec.max_border_px:
        reasons.append("cut_by_image_border")
    if meas["occluded_boundary_frac"] > spec.max_occluded_boundary_frac:
        reasons.append("occluded_boundary")
    if meas["n_points"] >= 5:
        if max(meas["extent_m"]) > spec.max_extent_m:
            reasons.append("extent_too_large")
        if max(meas["extent_m"]) < spec.min_extent_m:
            reasons.append("extent_too_small")
    if obs is not None:
        sig = float(np.linalg.norm(obs.sigma_pos_m))
        meas["sigma_norm_m"] = round(sig, 4)
        if not math.isfinite(sig) or sig > spec.max_sigma_m:
            reasons.append("uncertain")
        if spec.max_normal_up is not None:
            if obs.surface_normal is None:
                reasons.append("normal_unavailable")
            else:
                nu = float(np.dot(np.asarray(obs.surface_normal, float), np.asarray(up, float)))
                meas["normal_up"] = round(nu, 3)
                if nu > spec.max_normal_up:
                    reasons.append("faces_up")
    return GateDecision(not reasons, spec.concept_class, tuple(reasons), tuple(sorted(meas.items())))


# Readiness to turn a gated observation into an actuation target. OFF until a held-out capture with TRUE-VISIBLE targets
# passes (outlet: >= 80 % of visible views accepted within 10 mm, 0 negatives) and identity beyond evidence quality is
# established. Changing these is a reviewed code change.
TARGET_READINESS = {"outlet": False, "button": False}


def actionable_target(decision: GateDecision) -> Tuple[bool, str]:
    """Whether a gated observation may be used as a place/press target. Fail-closed."""
    if not decision.accepted:
        return False, "gate_refused:" + ",".join(decision.reasons)
    if not TARGET_READINESS.get(decision.concept_class, False):
        return False, "readiness_off_evidence_gate_only_not_identity"
    return True, "ok"
