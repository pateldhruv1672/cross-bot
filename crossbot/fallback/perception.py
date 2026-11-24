"""Perceived targets for fallback primitives: the robot's own measured observations, never privileged state.

perceive() asks the context for FRESH observations of a concept (ctx.perceive(concept, sensors, since_s) -> list of
crossbot-perception/observation-v1 records or ObjectObservation objects) and returns the best one as a target dict

    {'pos': [x, y, z] (map frame, m), 'cov': 3x3, 'sigma': max std (m), 'obs_id', 'sensor', 'stamp', 'frame', 'extent'}

Two record schemas are accepted:
- crossbot-perception/observation-v1 (centroid + 3x3 covariance + extent);
- crossbot-perception/pose-v1 (perception/manip.py): validated with the SHARED validator
  crossbot.perception.manip.validate_pose_record (fail closed if it is not importable), clock checked against
  ctx.sensor_clock, map frame must already be ctx.map_frame (the adapter re-expresses it with a capture-matched
  transform; this module never invents one), quality flags reporting failed/truncated/unobservable fits refused.
  The target additionally carries T, orientation_measured, surface normal (+ covariance) and grasp CANDIDATES.

Covariance is a plausibility filter here, NOT safety evidence: it is uncalibrated until perception publishes coverage
calibration (record provenance covariance_calibration_id). Actuating primitives call perceive(require_calibrated=True)
and therefore refuse targets without it.

It refuses (PrimitiveFailed): no observation, not measured (RGB-only / no valid depth), observation older than the
freshness bound, uncertainty above the bound, wrong map frame, and any record whose provenance marks it as privileged
(simulator ground truth, layout prior, USD prim pose, success oracle). This is the sim-to-real contract
(state/simToReal/sameSystemContract): deployed execution consumes sensors, not the simulator.
"""
from __future__ import annotations
import math
import numpy as np
from typing import Any, Dict, List, Optional, Sequence

from .api import PrimitiveFailed

PRIVILEGED_MARKERS = ("ground_truth", "truth", "privileged", "layout", "usd", "prim", "oracle", "sim_state", "authored")


def _rec(o) -> Dict[str, Any]:
    if hasattr(o, "to_record"):
        return o.to_record()
    return dict(o)


def is_privileged(r: Dict[str, Any]) -> Optional[str]:
    prov = r.get("provenance") or {}
    if isinstance(prov, (list, tuple)):
        prov = dict(prov)
    fields = [str(r.get("source", "")), str(r.get("status", "")), str(prov.get("source", "")), str(prov.get("kind", "")),
              str(r.get("sensor_id", ""))]
    for f in fields:
        low = f.lower()
        for m in PRIVILEGED_MARKERS:
            if m in low and low not in ("", "none"):
                return f"privileged source {f!r}"
    if r.get("privileged"):
        return "record flagged privileged"
    return None


POSE_SCHEMA = "crossbot-perception/pose-v1"
BAD_QUALITY = ("fail", "truncat", "unobserv")


def _prov(r) -> Dict[str, Any]:
    prov = r.get("provenance") or {}
    return dict(prov) if isinstance(prov, (list, tuple)) else dict(prov)


def calibration_id(r: Dict[str, Any]) -> Optional[str]:
    v = r.get("covariance_calibration_id") or _prov(r).get("covariance_calibration_id")
    return str(v) if v else None


def pose_v1_problem(ctx, r: Dict[str, Any]) -> Optional[str]:
    """None when a pose-v1 record may be used as a target; otherwise the refusal reason."""
    try:
        from crossbot.perception.manip import validate_pose_record
    except Exception as e:                                    # shared contract missing -> never accept the record
        return f"pose-v1 validator unavailable ({type(e).__name__}); refusing unvalidated pose"
    errs = validate_pose_record(r)
    if errs:
        return "pose-v1 invalid: " + "; ".join(errs[:3])
    clock = getattr(ctx, "sensor_clock", None)
    if not clock:
        return "context declares no sensor clock; cannot compare capture stamps"
    if r.get("clock") != clock or any(sf.get("clock") != clock for sf in r["source_frames"]):
        return f"capture clock {r.get('clock')!r} != context sensor clock {clock!r}"
    flags = [str(f).lower() for f in (r.get("quality") or {}).get("flags", [])]
    bad = [f for f in flags if any(b in f for b in BAD_QUALITY)]
    if bad:
        return "pose quality flags " + ", ".join(bad)
    return None


def target_from_pose(r: Dict[str, Any]) -> Dict[str, Any]:
    T = np.asarray(r["T"], float); C = np.asarray(r["cov6"], float)
    sig = float(np.sqrt(np.max(np.diag(C)[:3])))
    dims = [float(v) for v in (r.get("dims_m") or [])]
    gf = r.get("grasp_frames") or {}
    return {"pos": T[:3, 3].tolist(), "cov": C[:3, :3].tolist(), "sigma": round(sig, 5), "obs_id": r.get("obs_id"),
            "sensor": r.get("sensor_id"), "stamp": r.get("stamp_s"), "frame": r.get("frame"), "clock": r.get("clock"),
            "extent": dims if len(dims) == 3 else [], "concept": r.get("concept"), "score": _prov(r).get("score"),
            "schema": POSE_SCHEMA, "T": T.tolist(), "orientation_measured": [bool(v) for v in r["orientation_measured"]],
            "normal": list(r["surface_normal"]) if r.get("surface_normal") is not None else None,
            "normal_cov": r.get("surface_normal_cov"),
            "grasp_candidates": {k: {"T": v["T"], "orientation_measured": v["orientation_measured"],
                                     "status": v.get("status", "geometric_candidate_not_verified_grasp")} for k, v in gf.items()},
            "calibration_id": r.get("calibration_id"), "cov_calibration_id": calibration_id(r)}


def target_from(r: Dict[str, Any]) -> Dict[str, Any]:
    cov = r.get("covariance_m2")
    sig = max(math.sqrt(max(float(cov[i][i]), 0.0)) for i in range(3)) if cov else float("inf")
    return {"pos": [float(v) for v in r["centroid_m"]], "cov": [[float(v) for v in row] for row in cov] if cov else None,
            "sigma": round(sig, 5), "obs_id": r.get("obs_id"), "sensor": r.get("sensor_id"), "stamp": r.get("stamp_s"),
            "frame": r.get("map_frame"), "extent": list(r.get("extent_m") or []), "concept": r.get("concept"),
            "score": r.get("score"), "schema": r.get("schema", "crossbot-perception/observation-v1"),
            "normal": r.get("normal"), "normal_cov": r.get("normal_cov"), "cov_calibration_id": calibration_id(r)}


def perceive(ctx, prim: str, concept: str, sensors: Optional[Sequence[str]] = None, max_age_s: float = 2.0,
             max_sigma_m: float = 0.02, frame: Optional[str] = None, now: Optional[float] = None,
             require_calibrated: bool = False) -> Dict[str, Any]:
    if not hasattr(ctx, "perceive"):
        raise PrimitiveFailed(prim, "context has no perception service; refusing to use any other target source")
    now = ctx.now() if now is None and hasattr(ctx, "now") else now
    if now is None or not math.isfinite(float(now)):
        raise PrimitiveFailed(prim, "no finite sensor-domain clock; cannot establish observation freshness")
    try:
        raw = ctx.perceive(concept, list(sensors or []), (now - max_age_s) if now is not None else None)
    except Exception as e:
        raise PrimitiveFailed(prim, f"perception failed for {concept!r}: {type(e).__name__}: {e}") from None
    recs = [_rec(o) for o in (raw or [])]
    why: List[str] = []
    good = []
    for r in recs:
        p = is_privileged(r)
        if p:
            why.append(p); continue
        if not r.get("source") and not (r.get("provenance") or {}):
            why.append(f"{r.get('obs_id')}: unknown provenance (no source, no provenance); not usable as a target"); continue
        if r.get("robot_id") != getattr(ctx, "robot", None):
            why.append("observation belongs to another robot"); continue
        if sensors and r.get("sensor_id") not in sensors:
            why.append("observation comes from an unrequested sensor"); continue
        if r.get("schema") == POSE_SCHEMA:
            prob = pose_v1_problem(ctx, r)
            if prob:
                why.append(f"{r.get('obs_id')}: {prob}"); continue
            if r.get("concept") != concept:
                continue
            stamp = float(r["stamp_s"])
            if not math.isfinite(stamp) or stamp > float(now) + 0.1:
                why.append("invalid or future timestamp"); continue
            if float(now) - stamp > max_age_s:
                why.append(f"{r.get('obs_id')}: {float(now) - stamp:.1f} s old (> {max_age_s} s)"); continue
            expected_frame = frame or getattr(ctx, "map_frame", "world")
            if r["frame"] != expected_frame:
                why.append(f"{r.get('obs_id')}: frame {r['frame']} != {expected_frame} (adapter must re-express with a capture-matched transform)"); continue
            t = target_from_pose(r)
        else:
            t = _legacy(ctx, r, concept, sensors, now, max_age_s, frame, why)
            if t is None:
                continue
        if t["sigma"] > max_sigma_m:
            why.append(f"{t.get('obs_id')}: sigma {t['sigma'] * 1000:.1f} mm > {max_sigma_m * 1000:.0f} mm"); continue
        if require_calibrated and not t.get("cov_calibration_id"):
            why.append(f"{t.get('obs_id')}: covariance not calibrated (no coverage evidence); not usable for actuation"); continue
        good.append(t)
    if not good:
        raise PrimitiveFailed(prim, f"no fresh measured observation of {concept!r}" + (f" ({'; '.join(why[:4])})" if why else ""))
    good.sort(key=lambda t: (t["sigma"], -(t["score"] or 0)))
    return good[0]


def _legacy(ctx, r, concept, sensors, now, max_age_s, frame, why) -> Optional[Dict[str, Any]]:
    """crossbot-perception/observation-v1 checks; returns a target or None (reason appended to why)."""
    if not r.get("obs_id") or not r.get("map_frame") or r.get("stamp_s") is None:
        why.append("missing observation id, frame or timestamp"); return None
    if not r.get("measured") or r.get("centroid_m") is None:
        why.append(f"{r.get('obs_id')}: not measured (no valid depth)"); return None
    try:
        stamp = float(r["stamp_s"])
        pos = np.asarray(r.get("centroid_m"), dtype=float)
        cov = np.asarray(r.get("covariance_m2"), dtype=float)
        if not math.isfinite(stamp) or stamp > float(now) + 0.1:
            why.append("invalid or future timestamp"); return None
        if pos.shape != (3,) or not np.isfinite(pos).all():
            why.append("invalid metric position"); return None
        if cov.shape != (3, 3) or not np.isfinite(cov).all() or not np.allclose(cov, cov.T, atol=1e-10):
            why.append("invalid covariance"); return None
        if np.linalg.eigvalsh(cov).min() < -1e-12:
            why.append("covariance is not positive semidefinite"); return None
    except (TypeError, ValueError):
        why.append("invalid timestamp, position or covariance"); return None
    if r.get("concept") not in (None, concept):
        return None
    if not r.get("measured") or r.get("centroid_m") is None:
        why.append(f"{r.get('obs_id')}: not measured (no valid depth)"); return None
    if now is not None and r.get("stamp_s") is not None and now - float(r["stamp_s"]) > max_age_s:
        why.append(f"{r.get('obs_id')}: {now - float(r['stamp_s']):.1f} s old (> {max_age_s} s)"); return None
    expected_frame = frame or getattr(ctx, "map_frame", "world")
    if r.get("map_frame") != expected_frame:
        why.append(f"{r.get('obs_id')}: frame {r.get('map_frame')} != {expected_frame}"); return None
    return target_from(r)
