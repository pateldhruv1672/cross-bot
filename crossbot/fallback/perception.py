"""Perceived targets for fallback primitives: the robot's own measured observations, never privileged state.

perceive() asks the context for FRESH observations of a concept (ctx.perceive(concept, sensors, since_s) -> list of
crossbot-perception/observation-v1 records or ObjectObservation objects) and returns the best one as a target dict

    {'pos': [x, y, z] (map frame, m), 'cov': 3x3, 'sigma': max std (m), 'obs_id', 'sensor', 'stamp', 'frame', 'extent'}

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


def target_from(r: Dict[str, Any]) -> Dict[str, Any]:
    cov = r.get("covariance_m2")
    sig = max(math.sqrt(max(float(cov[i][i]), 0.0)) for i in range(3)) if cov else float("inf")
    return {"pos": [float(v) for v in r["centroid_m"]], "cov": [[float(v) for v in row] for row in cov] if cov else None,
            "sigma": round(sig, 5), "obs_id": r.get("obs_id"), "sensor": r.get("sensor_id"), "stamp": r.get("stamp_s"),
            "frame": r.get("map_frame"), "extent": list(r.get("extent_m") or []), "concept": r.get("concept"),
            "score": r.get("score")}


def perceive(ctx, prim: str, concept: str, sensors: Optional[Sequence[str]] = None, max_age_s: float = 2.0,
             max_sigma_m: float = 0.02, frame: Optional[str] = None, now: Optional[float] = None) -> Dict[str, Any]:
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
        if r.get("robot_id") != getattr(ctx, "robot", None):
            why.append("observation belongs to another robot"); continue
        if sensors and r.get("sensor_id") not in sensors:
            why.append("observation comes from an unrequested sensor"); continue
        if not r.get("obs_id") or not r.get("map_frame") or r.get("stamp_s") is None:
            why.append("missing observation id, frame or timestamp"); continue
        if not r.get("measured") or r.get("centroid_m") is None:
            why.append(f"{r.get('obs_id')}: not measured (no valid depth)"); continue
        try:
            stamp = float(r["stamp_s"])
            pos = np.asarray(r.get("centroid_m"), dtype=float)
            cov = np.asarray(r.get("covariance_m2"), dtype=float)
            if not math.isfinite(stamp) or stamp > float(now) + 0.1:
                why.append("invalid or future timestamp"); continue
            if pos.shape != (3,) or not np.isfinite(pos).all():
                why.append("invalid metric position"); continue
            if cov.shape != (3, 3) or not np.isfinite(cov).all() or not np.allclose(cov, cov.T, atol=1e-10):
                why.append("invalid covariance"); continue
            if np.linalg.eigvalsh(cov).min() < -1e-12:
                why.append("covariance is not positive semidefinite"); continue
        except (TypeError, ValueError):
            why.append("invalid timestamp, position or covariance"); continue
        if r.get("concept") not in (None, concept):
            continue
        if not r.get("measured") or r.get("centroid_m") is None:
            why.append(f"{r.get('obs_id')}: not measured (no valid depth)"); continue
        if now is not None and r.get("stamp_s") is not None and now - float(r["stamp_s"]) > max_age_s:
            why.append(f"{r.get('obs_id')}: {now - float(r['stamp_s']):.1f} s old (> {max_age_s} s)"); continue
        expected_frame = frame or getattr(ctx, "map_frame", "world")
        if r.get("map_frame") != expected_frame:
            why.append(f"{r.get('obs_id')}: frame {r.get('map_frame')} != {expected_frame}"); continue
        t = target_from(r)
        if t["sigma"] > max_sigma_m:
            why.append(f"{r.get('obs_id')}: sigma {t['sigma'] * 1000:.1f} mm > {max_sigma_m * 1000:.0f} mm"); continue
        good.append(t)
    if not good:
        raise PrimitiveFailed(prim, f"no fresh measured observation of {concept!r}" + (f" ({'; '.join(why[:4])})" if why else ""))
    good.sort(key=lambda t: (t["sigma"], -(t["score"] or 0)))
    return good[0]
