"""Top-camera perception and single-step coverage (pure Python, no Isaac): the ADDED g1_top_cam observation contract.

* people_from_masks / tables_from_masks: SAM 3 masks (the team perception path: crossbot.perception.sam3_client, same 'person' /
  'table' concepts and thresholds as the Go2 scan jobs) on the SAME frame's RGB, lifted with that frame's depth and the camera
  pose from the robot's own encoders. Person = bearing, range, position in the robot base frame and a spread-based std.
  Table = the observed top surface (centre, extent, height, near edge and its bearing, free space measured beyond each side,
  whether the view clipped it); a layout id is attached only as a labelled hint, never as the geometry.
* PerceptionWorker: runs the segmenter off the physics thread on the newest submitted frame; results are keyed by frame id.
  Status is explicit: 'pending' (not yet segmented), 'unavailable' (segmenter missing or failed, with the reason) or 'ok'.
  An empty list only ever means 'segmented and none found'.
* evaluate_step: for ONE requested step (advance / turn / base command), the fraction of the space it would newly enter that the
  frame's sensors observed (seen through or onto), with the unseen regions. Read-only evidence for the existing safety veto;
  it never proposes, compares or ranks steps. 'unknown' (with the reason) when the observation cannot support it.
"""
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

PERSON_MIN_SCORE = 0.5            # Go2 people_job threshold (no VLM confirmation on this path; labelled)
PERSON_MIN_PX = 80
PERSON_Z = (0.05, 2.2)
TABLE_MIN_PX = 200
TABLE_TOP_Z = (0.55, 0.95)
COVER_Z = (0.15, 0.45, 0.80, 1.15)
COVER_STEP_M = 0.05
PERSON_MARGIN_M = 0.30            # carry_clearance.PERSON_M (person clearance)
RAY_TOL_M = 0.05
LIDAR_BIN_DEG = (1.0, 2.0)


def _label(d) -> str:
    return str(getattr(d, "label", None) or getattr(d, "concept", None) or "")


def _lift(depth, K, T_base_cam, base_h, mask):
    v, u = np.nonzero(mask)
    z = np.asarray(depth, float)[v, u]
    pc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1)
    P = (T_base_cam[:3, :3] @ pc.T).T + T_base_cam[:3, 3]; P[:, 2] += base_h
    return P


SELF_FRACTION = 0.5               # logging only: a detection this much on the own body is reported as a self hit
CLUSTER_GAP_M = 0.30              # a gap this large in sorted camera depth splits a mask's points into separate clusters
PERSON_MIN_POINTS = 50


def _depth_clusters(z: np.ndarray, gap: float = CLUSTER_GAP_M) -> List[np.ndarray]:
    """Index arrays of the depth clusters of z (1-D gap split). Never discards a cluster: callers decide what to publish."""
    if len(z) == 0:
        return []
    order = np.argsort(z); cuts = np.nonzero(np.diff(z[order]) > gap)[0] + 1
    return np.split(order, cuts)


SELF_NEAR_SEGMENT_M = 0.10        # P1c: leftover non-own points must lie within this of an arm segment's surface. UNMEASURED threshold
                                  # (coordinator decision composeFixesV5/v10Review/P1c), not calibrated on real arm returns.


def _near_own_segments(P: np.ndarray, frame: Dict, margin: float = SELF_NEAR_SEGMENT_M) -> np.ndarray:
    """True for points within `margin` of the surface of one of the frame's encoder-FK arm/hand segments (axis distance <= r + margin)."""
    from crossbot.robots.g1.ego_motion import _seg_dist, SELF_R
    near = np.zeros(len(P), bool)
    for sg in frame.get("self_segments_base") or []:
        near |= _seg_dist(P, sg[0], sg[1]) <= (float(sg[2]) if len(sg) > 2 else SELF_R) + margin
    return near


EDGE_BLEED_PX = 2                 # edge bleed (v14r1Followup/edgeBleedDecision + teamReview): own-body pixel of the same mask within this many px
EDGE_BLEED_MAX_FRACTION = 0.10    # bleed points above this fraction of the mask's own-body points are NOT discounted
# Accepted limit (ledger): a person whose ENTIRE visible mask lies within EDGE_BLEED_PX of the own silhouette and more than
# CLUSTER_GAP_M behind it would be counted as edge bleed, not listed as a person. Clearance/coverage are unaffected (they use all
# depth returns, not person masks). Measured basis: v14_r1, bleed 1-2 px past the right fingertips, 0.93-0.97 m deeper.


def _edge_bleed(depth: np.ndarray, v: np.ndarray, u: np.ndarray, own: np.ndarray, gap: float = CLUSTER_GAP_M) -> Dict:
    """For every mask point (v/u from np.nonzero(m), `own` its own-body flags): in_band = an own-body pixel of the SAME mask lies
    within EDGE_BLEED_PX px; bleed = in_band and more than `gap` deeper than the nearest-depth own pixel in that window
    (background seen at the own silhouette edge)."""
    H, W = depth.shape
    od = np.full((H, W), np.inf); od[v[own], u[own]] = depth[v[own], u[own]]
    mn = np.full(len(v), np.inf); r = EDGE_BLEED_PX
    for dv in range(-r, r + 1):
        for du in range(-r, r + 1):
            mn = np.minimum(mn, od[np.clip(v + dv, 0, H - 1), np.clip(u + du, 0, W - 1)])
    in_band = np.isfinite(mn)
    jump = np.where(in_band, depth[v, u] - mn, -np.inf)
    return {"in_band": in_band, "bleed": in_band & (jump > gap), "jump": jump}


def people_from_masks(dets, depth, K, T_base_cam, base_h, sigma_xy=0.0, self_frame: Optional[Dict] = None,
                      self_out: Optional[List[Dict]] = None, unresolved_out: Optional[List[Dict]] = None,
                      below_score_out: Optional[List[Dict]] = None) -> List[Dict]:
    """People from SAM 3 'person' masks + this frame's depth (base frame). Every person detection ends in exactly one place:

    - items: each depth cluster (gap > CLUSTER_GAP_M in camera depth) of the mask's non-own points in the person height band with at
      least PERSON_MIN_POINTS points (P1b: only own-body points are removed, ego_motion.own_body_mask);
    - self_out (own body, P1c): no person item, at least PERSON_MIN_POINTS own-body points AND every leftover non-own point in the
      person band within SELF_NEAR_SEGMENT_M (unmeasured) of an arm segment's surface;
    - unresolved_out (P1c): anything else that yields no person item, e.g. no usable depth, a sparse mask, clusters below the point
      minimum, or leftover points away from the arms: {k, score, box, valid_depth_px, cluster_points, why}. Consumers refuse motion
      while it is non-empty (refuse-only);
    - below_score_out: 'person' detections under PERSON_MIN_SCORE, logged (not people, not unresolved)."""
    out = []
    depth = np.asarray(depth, float)
    for k, d in enumerate(dets):
        if _label(d) != "person":
            continue
        box = [round(float(v), 1) for v in d.box_xyxy]
        if float(d.score) < PERSON_MIN_SCORE:
            if below_score_out is not None:
                below_score_out.append({"k": k, "score": round(float(d.score), 3), "box_xyxy": box, "min_score": PERSON_MIN_SCORE})
            continue
        mask = np.asarray(d.mask, bool)
        m = mask & np.isfinite(depth) & (depth > 0.2) & (depth < 8.0)
        valid = int(m.sum())

        def unresolved(why, clusters=(), edge_bleed=None):
            if unresolved_out is not None:
                unresolved_out.append({"k": k, "score": round(float(d.score), 3), "box_xyxy": box, "mask_px": int(mask.sum()),
                                       "valid_depth_px": valid, "cluster_points": [int(c) for c in clusters], "why": why,
                                       "edge_bleed": edge_bleed})

        if valid < PERSON_MIN_PX:
            unresolved(f"{valid} valid depth px in the mask (< {PERSON_MIN_PX}; depth limits 0.2-8.0 m): no position measurable")
            continue
        zc = depth[m]
        P = _lift(depth, K, T_base_cam, base_h, m)
        own = np.zeros(len(P), bool)
        if self_frame is not None:
            from crossbot.robots.g1.ego_motion import own_body_mask
            own = np.asarray(own_body_mask(P, self_frame), bool)
        band = (P[:, 2] > PERSON_Z[0]) & (P[:, 2] < PERSON_Z[1])
        keep = ~own & band
        Pk, zk = P[keep], zc[keep]
        clusters = _depth_clusters(zk)
        sizes = [len(ix) for ix in clusters]
        published = []
        for ci, ix in enumerate(clusters):
            Q = Pk[ix]
            if len(Q) < PERSON_MIN_POINTS:
                continue
            c = np.median(Q[:, :2], 0); spread = float(np.median(np.linalg.norm(Q[:, :2] - c, axis=1)))
            published.append({"k": k, "cluster": ci, "score": round(float(d.score), 3), "xy_base": [round(float(c[0]), 3), round(float(c[1]), 3)],
                              "range_m": round(float(np.hypot(*c)), 3), "bearing_deg": round(math.degrees(math.atan2(c[1], c[0])), 1),
                              "nearest_point_m": round(float(np.min(np.hypot(Q[:, 0], Q[:, 1]))), 3),
                              "std_m": round(float(math.hypot(spread, sigma_xy)), 3), "z_top_m": round(float(np.percentile(Q[:, 2], 97)), 3),
                              "n_points": int(len(Q)), "depth_m": [round(float(zk[ix].min()), 3), round(float(zk[ix].max()), 3)],
                              "self_points_removed": int(own.sum()), "mask_points": int(len(P)), "clusters_in_mask": len(clusters),
                              "small_cluster_points": [int(n) for n in sizes if n < PERSON_MIN_POINTS], "box_xyxy": box})
        out.extend(published)
        n_own = int(own.sum())
        if published:
            if n_own >= PERSON_MIN_POINTS and self_out is not None:      # mixed mask: logged; its person clusters are published above
                self_out.append({"k": k, "score": round(float(d.score), 3), "self_points_removed": n_own, "mask_points": int(len(P)),
                                 "inside_own_body_fraction": round(n_own / len(P), 3), "person_clusters_published": len(published),
                                 "box_xyxy": box, "why": "own-body points removed from a mixed mask; its person cluster(s) are in items"})
            continue
        # no person item from this detection: own body only under the strict P1c rule, otherwise unresolved.
        # Edge bleed: only for masks with >= PERSON_MIN_POINTS own points, only when EVERY non-own person-band mask point lies inside the
        # EDGE_BLEED_PX band around the mask's own pixels, and only up to EDGE_BLEED_MAX_FRACTION of the own points. Bleed points
        # are logged and not counted; every other leftover point still faces the unchanged SELF_NEAR_SEGMENT_M rule.
        bleed_log = None; cnt = np.ones(len(Pk), bool)
        if self_frame is not None and n_own >= PERSON_MIN_POINTS and len(Pk):
            v_m, u_m = np.nonzero(m)
            eb = _edge_bleed(depth, v_m, u_m, own)
            non_own = ~own
            out_band = int((keep & ~eb["in_band"]).sum())             # non-own PERSON-BAND points (what P1c counts) outside the band
            out_band_other = int((non_own & ~band & ~eb["in_band"]).sum())  # outside the person band: never counted by P1c, logged only
            bl = eb["bleed"][keep]; vb, ub = v_m[keep][bl], u_m[keep][bl]
            bleed_log = {"edge_bleed_points": int(bl.sum()), "band_pixels": int((non_own & eb["in_band"]).sum()),
                         "non_own_outside_band_pixels": out_band, "non_own_outside_band_not_person_band": out_band_other, "own_points": n_own,
                         "px_band": EDGE_BLEED_PX, "depth_gap_m": CLUSTER_GAP_M, "max_fraction": EDGE_BLEED_MAX_FRACTION}
            if bl.any():
                bleed_log.update({"max_depth_jump_m": round(float(eb["jump"][keep][bl].max()), 3),
                                  "px_extent": {"u": [int(ub.min()), int(ub.max())], "v": [int(vb.min()), int(vb.max())]}})
            why_not = []
            if out_band:
                why_not.append(f"{out_band} non-own person-band mask points lie outside the {EDGE_BLEED_PX} px band")
            if bl.sum() > EDGE_BLEED_MAX_FRACTION * n_own:
                why_not.append(f"{int(bl.sum())} bleed points exceed {EDGE_BLEED_MAX_FRACTION:.0%} of {n_own} own points")
            bleed_log["discounted"] = bool(bl.any()) and not why_not
            if why_not:
                bleed_log["why_not"] = why_not
            if bleed_log["discounted"]:
                cnt = ~bl
        Pc = Pk[cnt]
        near = _near_own_segments(Pc, self_frame) if (self_frame is not None and len(Pc)) else np.zeros(len(Pc), bool)
        far = int(len(Pc) - near.sum())
        if self_frame is not None and n_own >= PERSON_MIN_POINTS and far == 0:
            if self_out is not None:
                Ps = P[own]
                self_out.append({"k": k, "score": round(float(d.score), 3), "self_points_removed": n_own, "mask_points": int(len(P)),
                                 "inside_own_body_fraction": round(n_own / len(P), 3),
                                 "range_m": round(float(np.hypot(*np.median(Ps[:, :2], 0))), 3),
                                 "nearest_point_m": round(float(np.min(np.hypot(Ps[:, 0], Ps[:, 1]))), 3),
                                 "leftover_in_person_band": int(len(Pk)), "leftover_beyond_near_m": 0,
                                 "near_segment_m": SELF_NEAR_SEGMENT_M, "near_segment_threshold": "unmeasured",
                                 "person_clusters_published": 0, "box_xyxy": box, "edge_bleed": bleed_log,
                                 "why": f"{n_own} own-body points; all {len(Pc)} counted leftover person-band points within {SELF_NEAR_SEGMENT_M} m of an arm segment (unmeasured threshold)"})
            continue
        if n_own >= PERSON_MIN_POINTS:
            why = (f"{n_own} own-body points, but {far} of {len(Pc)} counted leftover person-band points lie more than {SELF_NEAR_SEGMENT_M} m from "
                   f"every arm segment and no cluster reaches {PERSON_MIN_POINTS} points")
        elif not len(Pk):
            why = f"no mask points in the person height band {PERSON_Z} m after removing {n_own} own-body points"
        else:
            why = f"sparse: depth clusters {sizes} all below {PERSON_MIN_POINTS} points"
        unresolved(why, sizes, bleed_log)
    return out


def tables_from_masks(dets, depth, K, T_base_cam, base_h, other_pts: Optional[np.ndarray] = None,
                      map_tables: Optional[Dict] = None) -> List[Dict]:
    """Observed table tops. Free space beyond each side = distance from the side to the nearest non-table return (0.10-1.80 m
    high) within 1.0 m outward and the side's length (None when nothing was observed there: 'unobserved', not 'free')."""
    out = []
    depth = np.asarray(depth, float); H, W = depth.shape
    for k, d in enumerate(dets):
        if _label(d) != "table":
            continue
        mask = np.asarray(d.mask, bool)
        m = mask & np.isfinite(depth) & (depth > 0.2) & (depth < 6.0)
        if m.sum() < TABLE_MIN_PX:
            continue
        P = _lift(depth, K, T_base_cam, base_h, m)
        top = P[(P[:, 2] > TABLE_TOP_Z[0]) & (P[:, 2] < TABLE_TOP_Z[1])]
        if len(top) < 150:
            out.append({"k": k, "score": round(float(d.score), 3), "status": "rejected", "why": "no table-top surface in depth"})
            continue
        zt = float(np.median(top[:, 2])); top = top[np.abs(top[:, 2] - zt) < 0.03]
        xy = top[:, :2]; c = xy.mean(0)
        ev, evec = np.linalg.eigh(np.cov((xy - c).T)); ax = evec[:, ::-1]            # major axis first
        loc = (xy - c) @ ax; lo, hi = np.percentile(loc, 2, 0), np.percentile(loc, 98, 0)
        cen = c + ax @ ((lo + hi) / 2); half = (hi - lo) / 2
        corners = [cen + ax @ np.array([sx * half[0], sy * half[1]]) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        edges = []
        for i in range(4):
            a_, b_ = corners[i], corners[(i + 1) % 4]; mid = (a_ + b_) / 2; tdir = (b_ - a_) / max(np.linalg.norm(b_ - a_), 1e-9)
            nrm = np.array([tdir[1], -tdir[0]]); nrm = nrm if np.dot(nrm, mid - cen) > 0 else -nrm
            free = None; state = "unobserved"; seen_frac = 0.0
            if other_pts is not None and len(other_pts):
                Qa = other_pts[:, :2] - mid; obst = (other_pts[:, 2] > 0.10) & (other_pts[:, 2] < 1.80)
                along, out_ = Qa @ tdir, Qa @ nrm
                band = (np.abs(along) <= np.linalg.norm(b_ - a_) / 2) & (out_ > 0.03) & (out_ < 1.0)
                if (band & obst).any():
                    free, state = round(float(out_[band & obst].min()), 3), "bounded"
                elif band.sum() >= 30:                       # floor or other surfaces observed there, nothing standing in the band
                    state = "no_return_within_1m"
                L_ = np.linalg.norm(b_ - a_)                 # observed share of the 1 m band (0.1 m cells with any return)
                ia = np.floor((along[band] + L_ / 2) / 0.1).astype(int); io = np.floor(out_[band] / 0.1).astype(int)
                n_cells = max(1, int(math.ceil(L_ / 0.1)) * 10)
                seen_frac = round(len(set(zip(ia.tolist(), io.tolist()))) / n_cells, 3)
            else:
                seen_frac = 0.0
            edges.append({"mid_xy_base": [round(float(v), 3) for v in mid], "range_m": round(float(np.hypot(*mid)), 3),
                          "bearing_deg": round(math.degrees(math.atan2(mid[1], mid[0])), 1), "length_m": round(float(np.linalg.norm(b_ - a_)), 3),
                          "outward_xy": [round(float(v), 3) for v in nrm], "free_to_m": free, "free_state": state, "seen_fraction": seen_frac})
        near = min(edges, key=lambda e: e["range_m"])
        ys, xs = np.nonzero(mask)
        clipped = bool(len(xs) and (xs.min() <= 1 or ys.min() <= 1 or xs.max() >= W - 2 or ys.max() >= H - 2))
        rec = {"k": k, "score": round(float(d.score), 3), "status": "ok", "centre_xy_base": [round(float(v), 3) for v in cen],
               "top_z_m": round(zt, 3), "extent_m": [round(float(2 * half[0]), 3), round(float(2 * half[1]), 3)],
               "major_axis_base": [round(float(v), 3) for v in ax[:, 0]], "near_edge": near, "edges": edges, "n_points": int(len(top)),
               "clipped_by_view": clipped, "complete": not clipped}
        if map_tables:
            tid, dist = min(((t, float(np.hypot(*(np.asarray(v, float) - cen)))) for t, v in map_tables.items()), key=lambda x: x[1])
            rec["map_hint"] = {"id": tid if dist < 1.0 else None, "dist_m": round(dist, 3), "source": "layout prior (hint only, not geometry)"}
        out.append(rec)
    return out


class PerceptionWorker:
    """Segments the newest submitted frame in a background thread. make_segmenter() -> object with .segment(rgb, concepts);
    it is called lazily in the thread (never on the physics thread); failure makes every result 'unavailable' with the reason."""

    def __init__(self, make_segmenter: Callable, keep: int = 1000, map_tables: Optional[Dict] = None):
        # keep 1000 results: >= 180 s of frames at 5 Hz, so a held frame keeps its perception result (composeReal0530 E1/E3)
        self.make_segmenter, self.keep, self.map_tables = make_segmenter, keep, map_tables
        self._lock = threading.Lock(); self._todo = None; self._results: Dict[str, Dict] = {}; self._order: List[str] = []
        self._skipped: List[str] = []
        self._seg = None; self._seg_error = None; self._ev = threading.Event(); self._stop = False
        self.th = threading.Thread(target=self._run, daemon=True, name="g1_top_perception"); self.th.start()

    def submit(self, frame: Dict) -> None:
        """Newest wins while the worker is busy, but never silently (E7): a frame replaced before the worker picked it up gets
        an explicit 'skipped' result naming the frame that superseded it. Every frame the worker picks up is processed."""
        with self._lock:
            old = self._todo
            if old is not None and old.get("frame_id") not in self._results:
                self._results[old["frame_id"]] = {"status": "skipped", "frame_id": old["frame_id"],
                                                  "why": f"superseded by {frame.get('frame_id')} before the worker picked it up (worker busy)",
                                                  "capture_t_wall": old.get("t_wall"), "capture_t_sim": old.get("t_sim"), "done_wall": None}
                self._skipped.append(old["frame_id"]); self._trim()
            self._todo = frame
        self._ev.set()

    def _trim(self):
        while len(self._order) > self.keep:
            self._results.pop(self._order.pop(0), None)
        while len(self._skipped) > self.keep:
            self._results.pop(self._skipped.pop(0), None)

    def skipped(self) -> List[str]:
        with self._lock:
            return list(self._skipped)

    def result(self, frame_id) -> Dict:
        with self._lock:
            r = self._results.get(frame_id)
        if r is not None:
            return r
        if self._seg_error is not None:
            return {"status": "unavailable", "why": self._seg_error}
        return {"status": "pending", "why": "this frame has not been segmented yet (queued or in progress)"}

    def completed(self) -> List[str]:
        with self._lock:
            return list(self._order)

    def segmenter_provenance(self) -> Dict:
        """Where this worker's detections come from (segmenter provenance(): service, host, port, key_source; never the key),
        or why there is none yet."""
        if self._seg_error is not None:
            return {"status": "unavailable", "why": self._seg_error}
        seg = self._seg
        if seg is None:
            return {"status": "not_connected", "why": "segmenter not created yet (created on the first frame)"}
        prov = getattr(seg, "provenance", None)
        try:
            return {"status": "ok", **(prov() if callable(prov) else {"service": type(seg).__name__})}
        except Exception as e:                          # provenance must never break a publication
            return {"status": "error", "why": f"{type(e).__name__}: {str(e)[:200]}"}

    def stop(self):
        self._stop = True; self._ev.set()

    def _run(self):
        while not self._stop:
            self._ev.wait(1.0); self._ev.clear()
            with self._lock:
                fr, self._todo = self._todo, None
            if fr is None:
                continue
            fid = fr["frame_id"]; t0 = time.time()
            try:
                if self._seg is None and self._seg_error is None:
                    self._seg = self.make_segmenter()
                if self._seg is None:
                    raise RuntimeError(self._seg_error or "no segmenter")
                dets = self._seg.segment(fr["rgb"], ["person", "table"])
                selfp: List[Dict] = []; unres: List[Dict] = []; lows: List[Dict] = []
                T, K, zb = np.asarray(fr["T_base_cam"], float), np.asarray(fr["K"], float), float(fr.get("base_height_m") or 0.0)
                sig = float((fr.get("pose_est") or {}).get("sigma_xy_m") or 0.0)
                lid = fr.get("lidar") or {}
                tmask = np.zeros(np.shape(fr["depth"]), bool)
                for d in dets:
                    if _label(d) == "table":
                        tmask |= np.asarray(d.mask, bool)
                dd = np.asarray(fr["depth"], float)
                own = np.isfinite(dd) & (dd > 0.2) & (dd < 6.0) & ~tmask
                own[::2, :] = False; own[:, ::2] = False                        # every 4th pixel is enough
                other = _lift(dd, K, T, zb, own)
                if lid.get("xyz_base") is not None:
                    pl = np.asarray(lid["xyz_base"], float).copy(); pl[:, 2] += zb; other = np.vstack([other, pl])
                hint = None
                pe = fr.get("pose_est") or {}
                if self.map_tables and all(k in pe for k in ("x", "y", "yaw_deg")):     # layout ids as hints, via the OWN estimate
                    c_, s_ = math.cos(math.radians(pe["yaw_deg"])), math.sin(math.radians(pe["yaw_deg"]))
                    hint = {t: [c_ * (v[0] - pe["x"]) + s_ * (v[1] - pe["y"]), -s_ * (v[0] - pe["x"]) + c_ * (v[1] - pe["y"])] for t, v in self.map_tables.items()}
                done = time.time()
                res = {"status": "ok", "frame_id": fid, "segmenter": getattr(self._seg, "name", type(self._seg).__name__),
                       "capture_t_wall": fr.get("t_wall"), "capture_t_sim": fr.get("t_sim"), "picked_wall": t0, "done_wall": done,
                       "processing_s": round(done - t0, 3),
                       "latency_s": round(done - float(fr.get("t_wall") or t0), 3),     # capture to result (E7); consumers judge freshness
                       "people": {"status": "ok", "items": people_from_masks(dets, fr["depth"], K, T, zb, sig, self_frame=fr, self_out=selfp,
                                                                                unresolved_out=unres, below_score_out=lows),
                                  "self_detections": selfp, "unresolved": unres, "below_score": lows,
                                  "declares": ["items", "self_detections", "unresolved", "below_score"], "self_rule": "own-body points (ego_motion.own_body_mask) removed per mask; every remaining depth cluster >= 50 points is a person (P1b); a detection with no person item is own body only if >= 50 own points and every counted leftover person-band point is within 0.10 m (unmeasured) of an arm segment, else unresolved (P1c); edge bleed (all non-own person-band points within 2 px of own pixels, > 0.30 m deeper, <= 10% of own points) is logged and not counted"},
                       "tables": {"status": "ok", "items": tables_from_masks(dets, fr["depth"], K, T, zb, other, hint)},
                       "detections": [{"concept": _label(d), "score": round(float(d.score), 3)} for d in dets]}
            except Exception as ex:  # noqa: BLE001
                why = f"{type(ex).__name__}: {str(ex)[:200]}"
                if self._seg is None:
                    self._seg_error = "segmenter unavailable: " + why
                done = time.time()
                res = {"status": "unavailable", "frame_id": fid, "why": why, "capture_t_wall": fr.get("t_wall"), "capture_t_sim": fr.get("t_sim"),
                       "picked_wall": t0, "done_wall": done, "processing_s": round(done - t0, 3), "latency_s": round(done - float(fr.get("t_wall") or t0), 3)}
            with self._lock:
                self._results[fid] = res; self._order.append(fid)
                self._trim()


# ---------------------------------------------------------------- single-step coverage (read-only)
def _inside_poly(xy, poly):
    xy = np.atleast_2d(np.asarray(xy, float)); P = np.asarray(poly, float); x, y = xy[:, 0], xy[:, 1]; inside = np.zeros(len(xy), bool)
    j = len(P) - 1
    for i in range(len(P)):
        xi, yi = P[i]; xj, yj = P[j]
        inside ^= ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / ((yj - yi) if yj != yi else 1e-12) + xi); j = i
    return inside


def _grow(poly, d):
    poly = np.asarray(poly, float); c = poly.mean(0); n = poly - c; s = np.linalg.norm(n, axis=1, keepdims=True)
    return c + n * (1.0 + d / np.maximum(np.min(s), 1e-6))


def _placed(poly, x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw); P = np.asarray(poly, float)
    return np.stack([x + c * P[:, 0] - s * P[:, 1], y + s * P[:, 0] + c * P[:, 1]], 1)


@dataclass
class SensorView:
    """One frame in the robot base frame. kind 'depth': origin, R (optical -> base), depth (H,W m), K. kind 'lidar': origin,
    R (sensor -> base), points (N,3) in the base frame (z up from the floor)."""
    kind: str
    origin: np.ndarray
    R: np.ndarray
    points: Optional[np.ndarray] = None
    depth: Optional[np.ndarray] = None
    K: Optional[np.ndarray] = None
    fov_el_deg: Sequence[float] = (-7.0, 52.0)
    _bins: Optional[Dict] = field(default=None, repr=False)

    def observes(self, S):
        V = (S - self.origin) @ self.R; r = np.linalg.norm(V, axis=1)
        if self.kind == "lidar":
            NA, NE = int(round(360 / LIDAR_BIN_DEG[0])), int(round(180 / LIDAR_BIN_DEG[1]))
            if self._bins is None:                       # farthest return per (azimuth, elevation) bin, vectorised
                Pp = (self.points - self.origin) @ self.R; rr = np.linalg.norm(Pp, axis=1)
                az = np.degrees(np.arctan2(Pp[:, 1], Pp[:, 0])); el = np.degrees(np.arcsin(np.clip(Pp[:, 2] / np.maximum(rr, 1e-9), -1, 1)))
                ka = np.clip(np.floor((az + 180) / LIDAR_BIN_DEG[0]).astype(int), 0, NA - 1); ke = np.clip(np.floor((el + 90) / LIDAR_BIN_DEG[1]).astype(int), 0, NE - 1)
                g = np.full(NA * NE, -1.0); np.maximum.at(g, ka * NE + ke, rr); self._bins = g
            az = np.degrees(np.arctan2(V[:, 1], V[:, 0])); el = np.degrees(np.arcsin(np.clip(V[:, 2] / np.maximum(r, 1e-9), -1, 1)))
            inf = (el >= self.fov_el_deg[0]) & (el <= self.fov_el_deg[1]) & (r >= 0.1)
            ka = np.clip(np.floor((az + 180) / LIDAR_BIN_DEG[0]).astype(int), 0, NA - 1); ke = np.clip(np.floor((el + 90) / LIDAR_BIN_DEG[1]).astype(int), 0, NE - 1)
            rb = self._bins[ka * NE + ke]
            return inf & (rb >= 0) & (rb >= r - RAY_TOL_M)
        z = V[:, 2]; H, W = self.depth.shape
        u = self.K[0, 0] * V[:, 0] / np.maximum(z, 1e-9) + self.K[0, 2]; v = self.K[1, 1] * V[:, 1] / np.maximum(z, 1e-9) + self.K[1, 2]
        ok = (z > 0.15) & (z < 12.0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        out = np.zeros(len(S), bool)
        d = self.depth[v[ok].astype(int), u[ok].astype(int)]
        out[np.nonzero(ok)[0]] = np.isfinite(d) & (d > 0) & (d >= z[ok] - RAY_TOL_M)
        return out


def views_from_frame(fr: Dict) -> List[SensorView]:
    """SensorViews of one captured frame in the robot base frame (z up from the floor): the top camera and its MID-360 scan."""
    zb = float(fr.get("base_height_m") or 0.0); T = np.asarray(fr["T_base_cam"], float)
    o = T[:3, 3].copy(); o[2] += zb
    out = [SensorView("depth", o, T[:3, :3], depth=np.asarray(fr["depth"], float), K=np.asarray(fr["K"], float))]
    lid = fr.get("lidar") or {}
    if lid.get("xyz_base") is not None and lid.get("T_base_lidar") is not None:
        Tl = np.asarray(lid["T_base_lidar"], float); ol = Tl[:3, 3].copy(); ol[2] += zb
        P = np.asarray(lid["xyz_base"], float).copy(); P[:, 2] += zb
        out.append(SensorView("lidar", ol, Tl[:3, :3], points=P, fov_el_deg=tuple(lid.get("fov_el_deg") or (-7.0, 52.0))))   # MID-360 default
    return out


def step_poses(step: Dict, dt_m: float = 0.05, dt_rad: float = math.radians(5.0)) -> List:
    """Base-frame poses (x, y, yaw) the step passes through, from the current pose (0, 0, 0)."""
    kind = step.get("kind")
    if kind == "advance":
        b = math.radians(float(step.get("bearing_deg", 0.0))); dist = float(step["distance_m"])
        turn = step.get("turn_first", True) and abs(b) >= math.radians(1.0)
        yaw = b if turn else 0.0
        poses = [(0.0, 0.0, 0.0)] + ([(0.0, 0.0, a) for a in np.linspace(0, b, max(2, int(abs(b) / dt_rad) + 1))[1:]] if turn else [])
        n = max(2, int(dist / dt_m) + 1)
        poses += [(s * math.cos(b), s * math.sin(b), yaw) for s in np.linspace(0, dist, n)[1:]]
        return poses
    if kind == "turn":
        a = math.radians(float(step["angle_deg"]))
        return [(0.0, 0.0, x) for x in np.linspace(0, a, max(2, int(abs(a) / dt_rad) + 1))]
    if kind == "base_cmd":
        vx, vy, wz, T = (float(step.get(k, 0.0)) for k in ("vx", "vy", "wz", "duration_s"))
        x = y = yaw = 0.0; out = [(0.0, 0.0, 0.0)]
        for _ in range(max(1, int(T / 0.1))):
            x += (vx * math.cos(yaw) - vy * math.sin(yaw)) * 0.1; y += (vx * math.sin(yaw) + vy * math.cos(yaw)) * 0.1; yaw += wz * 0.1
            out.append((x, y, yaw))
        return out
    raise ValueError(f"unknown step kind {kind!r} (advance | turn | base_cmd)")


def _evaluate(step: Dict, obs: Optional[Dict], frame: Optional[Dict], foot: Sequence, margin_m: float = PERSON_MARGIN_M):
    """evaluate_step's body: returns (result, samples S or None, seen mask or None)."""
    base = {"step": step, "note": "read-only coverage evidence for the safety veto; not a ranking or a step proposal",
            "frame_id": (obs or {}).get("frame_id"), "sensors": ["g1_top_cam (ADDED)", "MID-360"], "excluded": "head D435 depth not captured on this path"}
    if not obs or obs.get("status") != "ok":
        return {**base, "status": "unknown", "why": f"observation {(obs or {}).get('status', 'missing')}: {(obs or {}).get('why')}"}, None, None
    if frame is None or frame.get("frame_id") != obs.get("frame_id"):
        return {**base, "status": "unknown", "why": "the cited frame is no longer held by the executor"}, None, None
    try:
        poses = step_poses(step)
    except Exception as ex:  # noqa: BLE001
        return {**base, "status": "unknown", "why": f"step not understood: {ex}"}, None, None
    polys = [_placed(_grow(foot, margin_m), x, y, yaw) for (x, y, yaw) in poses]
    allp = np.vstack(polys); lo, hi = allp.min(0), allp.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1e-9, COVER_STEP_M), np.arange(lo[1], hi[1] + 1e-9, COVER_STEP_M))
    G = np.c_[gx.ravel(), gy.ravel()]
    keep = np.zeros(len(G), bool)
    for pl in polys[1:]:
        keep |= _inside_poly(G, pl)
    keep &= ~_inside_poly(G, polys[0])
    G = G[keep]
    S = np.vstack([np.c_[G, np.full(len(G), z)] for z in COVER_Z]) if len(G) else np.zeros((0, 3))
    seen = np.zeros(len(S), bool)
    for v in views_from_frame(frame):
        seen |= v.observes(S)
    regions = []
    for z in COVER_Z:
        m = (~seen) & np.isclose(S[:, 2], z)
        if m.any():
            regions.append({"z_m": z, "n": int(m.sum()), "x_m": [round(float(S[m, 0].min()), 2), round(float(S[m, 0].max()), 2)],
                            "y_m": [round(float(S[m, 1].min()), 2), round(float(S[m, 1].max()), 2)]})
    return ({**base, "status": "ok", "samples": int(len(S)), "seen": int(seen.sum()), "unseen": int((~seen).sum()),
             "seen_fraction": None if not len(S) else round(float(seen.mean()), 4), "unseen_regions": regions,
             "heights_m": list(COVER_Z), "margin_m": margin_m, "frame_t_wall": obs.get("t_wall")}, S, seen)


def evaluate_step(step: Dict, obs: Optional[Dict], frame: Optional[Dict], foot: Sequence, margin_m: float = PERSON_MARGIN_M) -> Dict:
    """Coverage of ONE requested step: samples of the space the grown footprint newly enters (heights COVER_Z), and which the
    frame's sensors saw through or onto. Evidence for the safety veto, never a ranking. Unknown (with the reason) when the
    observation is not ok, the frame is gone, or the step cannot be parsed."""
    return _evaluate(step, obs, frame, foot, margin_m)[0]


HISTORY_WINDOW_SIM_S = 10.0       # simClockTurnDiag: own stored frames at most this much sim time older than the current frame


def coverage_history(S: np.ndarray, seen_now: np.ndarray, frame: Dict, history: Sequence[Dict]) -> Dict:
    """DIAGNOSTIC ONLY (simClockTurnDiag; S18 journals it, decides nothing on it). For the current step's samples S (current base
    frame) and the current frame's seen mask, which samples the robot's OWN earlier frames saw: every history frame (ok at capture,
    0 < current t_sim - its t_sim <= HISTORY_WINDOW_SIM_S) is placed relative to the current one by the two own pose estimates
    (odometry), and its top-camera DEPTH view is tested (no lidar counted as seen). The step's status, seen, unseen and
    seen_fraction stay current-frame only. Counts per sample: seen_now, seen_history_only, unseen_both."""
    pc = frame.get("pose_est") or {}
    out = {"diagnostic_only": True, "decision_fields_unchanged": ["status", "seen", "unseen", "seen_fraction", "unseen_regions"],
           "window_sim_s": HISTORY_WINDOW_SIM_S, "sensor": "g1_top_cam depth only (MID-360 not counted as seen)",
           "pose_source": "own pose_est of each frame (odometry); uncertainty reported, not propagated into sample positions",
           "current": {"frame_id": frame.get("frame_id"), "t_sim": frame.get("t_sim"), "sigma_xy_m": pc.get("sigma_xy_m"),
                       "sigma_yaw_deg": pc.get("sigma_yaw_deg")},
           "frames": [], "excluded": []}
    try:
        tc_, xc, yc, yawc = float(frame["t_sim"]), float(pc["x"]), float(pc["y"]), math.radians(float(pc["yaw_deg"]))
        if not all(math.isfinite(v) for v in (tc_, xc, yc, yawc)):
            raise ValueError("not finite")
    except Exception as ex:  # noqa: BLE001
        return {**out, "status": "unknown", "why": f"current frame t_sim or own pose missing/not finite: {ex}"}
    W = np.c_[xc + math.cos(yawc) * S[:, 0] - math.sin(yawc) * S[:, 1], yc + math.sin(yawc) * S[:, 0] + math.cos(yawc) * S[:, 1]]
    hist = np.zeros(len(S), bool)
    from crossbot.robots.g1.top_camera import build_observation
    for h in history:
        fid = h.get("frame_id")
        if fid == frame.get("frame_id"):
            continue
        try:
            ph = h.get("pose_est") or {}; th = float(h["t_sim"]); xh, yh, yawh = float(ph["x"]), float(ph["y"]), math.radians(float(ph["yaw_deg"]))
            if not all(math.isfinite(v) for v in (th, xh, yh, yawh)):
                raise ValueError("not finite")
        except Exception as ex:  # noqa: BLE001
            out["excluded"].append({"frame_id": fid, "why": f"t_sim or own pose missing/not finite: {ex}"}); continue
        age = tc_ - th
        if not (0.0 < age <= HISTORY_WINDOW_SIM_S):
            out["excluded"].append({"frame_id": fid, "why": f"sim age {age:.2f} s outside (0, {HISTORY_WINDOW_SIM_S}]"}); continue
        oc = build_observation(h, float(h.get("t_wall") or 0.0))          # status at its own capture
        if oc.get("status") != "ok":
            out["excluded"].append({"frame_id": fid, "why": f"not ok at capture: {oc.get('why')}"}); continue
        c_, s_ = math.cos(yawh), math.sin(yawh); dx, dy = W[:, 0] - xh, W[:, 1] - yh
        Sh = np.c_[c_ * dx + s_ * dy, -s_ * dx + c_ * dy, S[:, 2]]
        dv = [v for v in views_from_frame(h) if v.kind == "depth"]
        sh_ = np.zeros(len(S), bool)
        for v in dv:
            sh_ |= v.observes(Sh)
        new = sh_ & ~seen_now & ~hist
        hist |= sh_
        rdx, rdy = xh - xc, yh - yc
        out["frames"].append({"frame_id": fid, "sim_age_s": round(age, 3), "sigma_xy_m": ph.get("sigma_xy_m"), "sigma_yaw_deg": ph.get("sigma_yaw_deg"),
                              "rel_pose_in_current": {"dx_m": round(math.cos(yawc) * rdx + math.sin(yawc) * rdy, 3),
                                                      "dy_m": round(-math.sin(yawc) * rdx + math.cos(yawc) * rdy, 3),
                                                      "dyaw_deg": round(((math.degrees(yawh - yawc) + 180) % 360) - 180, 2)},
                              "saw_samples": int(sh_.sum()), "added_beyond_now_and_earlier": int(new.sum())})
    out["counts"] = {"samples": int(len(S)), "seen_now": int(seen_now.sum()), "seen_history_only": int((hist & ~seen_now).sum()),
                     "unseen_both": int((~hist & ~seen_now).sum())}
    out["status"] = "ok" if out["frames"] else "no_history_frames"
    return out


PLACE_STANDOFF_M = 0.512          # delivery_stance.STANCE_D: pelvis to table edge (validated pickup stance; placement mirrors it)
FIT_STD_M = 0.02                  # table-top fit term added to the pose uncertainty (model value, labelled)


def team_tables(items: Sequence[Dict], pose_est: Optional[Dict], frame_id) -> List[Dict]:
    """Table candidates in the team layer's requested form (g1TopCamera/contractChanges/D_producerFieldsRequested):
    {id|null, frame, frame_id, centre, std_m, sides [{side, edge_mid, normal_deg, free, clear_m, seen_fraction}]}, base frame,
    plus the same in the lab frame through the robot's OWN pose estimate (labelled). free: True = observed and nothing standing
    within 1 m beyond the side, False = a return within 1 m (clear_m = its distance), None = not observed (clear_m None)."""
    pe = pose_est or {}
    has_pose = all(k in pe for k in ("x", "y", "yaw_deg"))
    yaw = math.radians(pe.get("yaw_deg", 0.0)); c_, s_ = math.cos(yaw), math.sin(yaw)
    lab = (lambda p: [round(pe["x"] + c_ * p[0] - s_ * p[1], 3), round(pe["y"] + s_ * p[0] + c_ * p[1], 3)]) if has_pose else (lambda p: None)
    sig_xy = float(pe.get("sigma_xy_m") or 0.0); sig_yaw = math.radians(float(pe.get("sigma_yaw_deg") or 0.0))
    out = []
    for t in items:
        if t.get("status") != "ok":
            continue
        cen = t["centre_xy_base"]; rng = float(np.hypot(*cen))
        sides = []
        for e in t["edges"]:
            nb = math.degrees(math.atan2(e["outward_xy"][1], e["outward_xy"][0]))
            toward = ((nb - math.degrees(math.atan2(-cen[1], -cen[0])) + 180) % 360) - 180
            name = "near" if abs(toward) <= 45 else ("far" if abs(toward) >= 135 else ("left" if toward < 0 else "right"))   # as seen from the robot
            st = e["free_state"]
            free = True if st == "no_return_within_1m" else (False if st == "bounded" else None)
            sides.append({"side": name, "edge_mid": e["mid_xy_base"], "edge_mid_lab": lab(e["mid_xy_base"]), "normal_deg": round(nb, 1),
                          "normal_deg_lab": round((nb + pe.get("yaw_deg", 0.0) + 180) % 360 - 180, 1) if has_pose else None,
                          "length_m": e["length_m"], "free": free, "clear_m": e["free_to_m"] if st == "bounded" else (1.0 if st == "no_return_within_1m" else None),
                          "clear_m_is_lower_bound": st == "no_return_within_1m", "seen_fraction": e.get("seen_fraction"), "range_m": e["range_m"]})
        mh = t.get("map_hint") or {}
        out.append({"id": mh.get("id"), "id_source": "layout hint: nearest mapped table within 1 m (not used for geometry)" if mh else None,
                    "frame": "base (x forward, y left, z up from the floor)", "frame_id": frame_id, "centre": cen, "centre_lab": lab(cen),
                    "std_m": round(float(math.sqrt(sig_xy ** 2 + (rng * sig_yaw) ** 2 + FIT_STD_M ** 2)), 3),
                    "std_note": "own pose sigma + range x yaw sigma + 2 cm fit (model)", "top_z_m": t["top_z_m"], "extent_m": t["extent_m"],
                    "complete": t["complete"], "clipped_by_view": t["clipped_by_view"], "score": t["score"], "sides": sides})
    return out
