"""Anonymous person sightings from the xArm station's own bird-eye RGB-D camera (E4 contract, core 0eccc79).

The station publishes them in ready.json "person_observations"; the team runtime (crossbot.agents.team.core.live
ready_person_facts) turns each into sees_person(xarm7_bimanual, person@x_y) with provenance. No identity (the Go2 team owns
it), no simulator reads: SAM 3 "person" masks on the bird-eye colour image, the aligned depth inside each mask, back-projected
with the camera intrinsics and its declared mount pose (station calibration), then shifted by the declared station mount
into the lab frame. Not VLM-confirmed (confirmed=false). The SAM 3 call runs in a worker thread with its own per-request
client, so the physics/skill loop never waits on it; frames are only grabbed while the station is idle.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

import numpy as np

SENSOR = "xArm station bird-eye D435i: SAM 3 person mask + aligned depth"


def people_from_frame(fr: Dict, dets, min_score: float = 0.35, min_px: int = 120, min_span_m: float = 0.30, min_top_z: float = 0.40,
                      z_band=(0.15, 2.3), max_range_m: float = 8.0) -> List[Dict[str, Any]]:
    """fr = {depth_mm (colour-aligned, 0 invalid), K (3x3), T_world_cam (colour optical, station frame)}; dets = SAM 3
    detections (concept, score, mask). One sighting per person mask: median floor position of the mask's 3-D points
    between z_band (floor at z = 0 in the station frame), kept when the visible part spans >= min_span_m in height and reaches
    min_top_z (the camera looks down at the table: a person 0.5 m beyond the table edge shows only the legs, up to ~0.45 m)."""
    d = np.asarray(fr["depth_mm"], np.float32) / 1000.0; K = np.asarray(fr["K"], float); T = np.asarray(fr["T_world_cam"], float)
    out = []
    for det in dets or []:
        if str(getattr(det, "concept", "person")) != "person" or float(getattr(det, "score", 1.0)) < min_score:
            continue
        m = np.asarray(det.mask, bool) & (d > 0.2) & (d < max_range_m)
        if int(m.sum()) < min_px:
            continue
        v, u = np.nonzero(m); z = d[v, u]
        Pc = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], axis=1)
        P = Pc @ T[:3, :3].T + T[:3, 3]
        P = P[(P[:, 2] > z_band[0]) & (P[:, 2] < z_band[1])]
        if len(P) < min_px // 2:
            continue
        top = float(np.percentile(P[:, 2], 95)); span = top - float(np.percentile(P[:, 2], 5))
        if top < min_top_z or span < min_span_m:
            continue
        xy = np.median(P[:, :2], axis=0); spread = float(np.percentile(np.linalg.norm(P[:, :2] - xy, axis=1), 80))
        out.append({"xy": [float(xy[0]), float(xy[1])], "top_z_m": round(top, 3), "span_m": round(span, 3), "n_points": int(len(P)),
                    "spread_m": round(spread, 3), "score": round(float(getattr(det, "score", 1.0)), 3)})
    return out


class PersonWatch:
    """Periodic person check on the bird-eye camera. Station frame in, lab frame out (offset = declared station mount)."""

    def __init__(self, period_s: float = 2.0, keep_s: float = 15.0, offset_xy=(0.0, 0.0),
                 segmenter_factory: Optional[Callable[[], Any]] = None):
        self.period_s, self.keep_s = float(period_s), float(keep_s)
        self.offset = np.asarray(list(offset_xy)[:2], float)
        self.factory = segmenter_factory; self.seg = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="xarm-person-watch")
        self.fut = None; self.last_t = -1e9; self.recs: List[Dict[str, Any]] = []
        self.frames = 0; self.errors = 0; self.last_error = None; self.last_latency_s = None

    def due(self, sim_t: float) -> bool:
        return self.period_s > 0 and self.fut is None and sim_t - self.last_t >= self.period_s

    def submit(self, sim_t: float, fr: Dict) -> None:
        fr = {"rgb": np.array(fr["rgb"], copy=True), "depth_mm": np.array(fr["depth_mm"], copy=True), "K": np.array(fr["K"], float),
              "T_world_cam": np.array(fr["T_world_cam"], float)}
        self.last_t = sim_t; self.fut = self.pool.submit(self._work, sim_t, fr)

    def _work(self, sim_t, fr):
        t0 = time.time()
        if self.seg is None:
            if self.factory is None:
                from crossbot.perception import station_obs as SO
                import os
                self.seg = SO.sam3_client(int(os.environ.get("CROSSBOT_SAM3_PORT", "18741")))
            else:
                self.seg = self.factory()
        dets = self.seg.segment(fr["rgb"], ["person"])
        return sim_t, people_from_frame(fr, dets), time.time() - t0

    def note_error(self, ex) -> None:
        self.errors += 1; self.last_error = f"{type(ex).__name__}: {ex}"[:200]

    def poll(self) -> None:
        if self.fut is None or not self.fut.done():
            return
        fut, self.fut = self.fut, None
        try:
            sim_t, people, lat = fut.result()
        except Exception as ex:
            self.note_error(ex); return
        self.frames += 1; self.last_latency_s = round(float(lat), 2)
        for p in people:
            xy = np.asarray(p["xy"], float)
            near = [r for r in self.recs if np.linalg.norm(np.asarray(r["xy"]) - xy) <= 0.5]
            t0 = min([r.get("t0", r["t"]) for r in near if sim_t - r["t"] <= 6.0] or [sim_t])
            self.recs = [r for r in self.recs if np.linalg.norm(np.asarray(r["xy"]) - xy) > 0.5]
            self.recs.append(dict(p, t=sim_t, t0=t0))
        self.recs = [r for r in self.recs if sim_t - r["t"] <= max(self.keep_s, 30.0)]

    def observations(self, sim_t: float) -> List[Dict[str, Any]]:
        rec = sorted((r for r in self.recs if sim_t - r["t"] <= self.keep_s), key=lambda r: -r["t"])
        kept = []
        for r in rec:
            if any(np.linalg.norm(np.asarray(r["xy"]) - np.asarray(q["xy"])) <= min(3.0, 1.2 * (q["t"] - r["t"]) + 0.3) for q in kept):
                continue
            kept.append(r)
        return [{"xy": [round(float(r["xy"][0] + self.offset[0]), 2), round(float(r["xy"][1] + self.offset[1]), 2)],
                 "std_m": round(float(min(0.6, max(0.25, 0.15 + r.get("spread_m", 0.2)))), 2), "age_s": round(sim_t - r["t"], 1),
                 "first_seen_age_s": round(sim_t - r.get("t0", r["t"]), 1), "sensor": SENSOR, "confirmed": False} for r in kept]

    def status(self) -> Dict[str, Any]:
        return {"period_s": self.period_s, "frames": self.frames, "errors": self.errors, "last_error": self.last_error,
                "last_latency_s": self.last_latency_s, "sensor": SENSOR, "pending": self.fut is not None}
