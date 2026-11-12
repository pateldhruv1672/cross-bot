"""Explicit object association across views, time and robots.

Per-video SAM 3 track IDs are local (one session, one sensor). They are used as EVIDENCE for continuity, never as
global identities. Global entity IDs are assigned here from geometry (Mahalanobis gate on map-frame centroids with
both covariances) + appearance (colour histogram) + concept agreement. When two entities fit about equally well the
observation stays UNRESOLVED (no merge, candidates recorded). Moves and disappearances are declared only when a
camera could actually see the remembered position (visibility.VISIBLE_CLEAR)."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .geometry import CHI2_3_99, mahalanobis2
from .types import ObjectObservation
from .visibility import VISIBLE_CLEAR, visibility


def color_hist(rgb: np.ndarray, mask: np.ndarray, bins: int = 8) -> Optional[np.ndarray]:
    """Normalised HSV-like (hue x saturation) histogram + value histogram of the masked pixels."""
    m = np.asarray(mask, bool)
    if m.sum() < 20:
        return None
    px = rgb[m].astype(np.float32) / 255.0
    mx = px.max(1); mn = px.min(1); d = mx - mn + 1e-6
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6.0
    s = np.where(mx > 1e-6, d / (mx + 1e-6), 0)
    hs, _, _ = np.histogram2d(h, s, bins=[bins, 4], range=[[0, 1], [0, 1]])
    vh, _ = np.histogram(mx, bins=bins, range=(0, 1))
    v = np.concatenate([hs.ravel(), vh]).astype(float)
    return v / max(v.sum(), 1e-9)


def hist_similarity(a, b) -> Optional[float]:
    if a is None or b is None:
        return None
    return float(np.sum(np.sqrt(a * b)))   # Bhattacharyya coefficient in [0, 1]


@dataclass
class AssociationConfig:
    gate_chi2: float = CHI2_3_99          # geometric gate (3 dof, 99 %)
    min_gate_floor_m: float = 0.03        # an absolute floor: centroids closer than this always pass the gate
    appearance_min: float = 0.55          # Bhattacharyya coefficient below which a geometric match is doubted
    ambiguity_margin: float = 0.15        # |score1 - score2| below this -> unresolved
    move_min_m: float = 0.10              # displacement that counts as a move (and beyond the gate)
    missing_after: int = 2                # VISIBLE_CLEAR non-detections before declaring an entity missing
    stale_after_s: float = 120.0          # freshness for queries
    track_weight: float = 0.25            # bonus for continuing the same per-video track


@dataclass
class Entity:
    entity_id: str
    concept: str
    centroid: np.ndarray
    cov: np.ndarray
    appearance: Optional[np.ndarray]
    first_seen_s: float
    last_seen_s: float
    n_obs: int = 1
    observers: set = field(default_factory=set)       # (robot, sensor)
    tracks: set = field(default_factory=set)          # (namespace, local id) evidence links
    status: str = "active"                            # active | moved | missing | provisional
    missing_count: int = 0
    history: List[dict] = field(default_factory=list)
    possibly_same_as: List[str] = field(default_factory=list)

    def summary(self, now_s: float, stale_after_s: float) -> dict:
        return {"entity_id": self.entity_id, "concept": self.concept, "centroid_m": np.round(self.centroid, 4).tolist(),
                "sigma_m": np.round(np.sqrt(np.diag(self.cov)), 4).tolist(), "first_seen_s": self.first_seen_s,
                "last_seen_s": self.last_seen_s, "age_s": round(now_s - self.last_seen_s, 3),
                "fresh": (now_s - self.last_seen_s) <= stale_after_s, "n_obs": self.n_obs, "status": self.status,
                "observers": sorted("/".join(o) for o in self.observers),
                "tracks": sorted(f"{a}#{b}" for a, b in self.tracks), "possibly_same_as": self.possibly_same_as}


@dataclass
class Association:
    obs_id: str
    decision: str                     # matched | new | unresolved | moved | not_measured
    entity_id: Optional[str]
    confidence: float
    candidates: List[dict]
    reason: str


class ObjectAssociator:
    def __init__(self, cfg: Optional[AssociationConfig] = None, map_frame: str = "world", id_prefix: str = "ent"):
        self.cfg = cfg or AssociationConfig()
        self.map_frame = map_frame
        self.entities: Dict[str, Entity] = {}
        self.events: List[dict] = []
        self._n = itertools.count(1)
        self.id_prefix = id_prefix

    # ------------------------------------------------------------------ helpers
    def _new_id(self, concept: str) -> str:
        slug = "".join(ch if ch.isalnum() else "_" for ch in concept.lower()).strip("_")[:24]
        return f"{self.id_prefix}_{slug}_{next(self._n):04d}"

    def _score(self, e: Entity, c, S, app, track) -> dict:
        d2 = mahalanobis2(c, S, e.centroid, e.cov)
        dist = float(np.linalg.norm(np.asarray(c) - e.centroid))
        geo_ok = d2 <= self.cfg.gate_chi2 or dist <= self.cfg.min_gate_floor_m
        sim = hist_similarity(app, e.appearance)
        geo = float(np.exp(-0.5 * min(d2, 50.0)))
        s = geo if sim is None else 0.6 * geo + 0.4 * sim
        same_track = track is not None and track in e.tracks
        if same_track:
            s += self.cfg.track_weight
        return {"entity_id": e.entity_id, "d2": round(d2, 3), "dist_m": round(dist, 4), "geo_ok": bool(geo_ok),
                "appearance": None if sim is None else round(sim, 3), "same_track": same_track, "score": round(s, 4)}

    def _update(self, e: Entity, o: ObjectObservation, c, S, app, track):
        # information-form fusion of the static position estimate
        Ie = np.linalg.inv(e.cov); Io = np.linalg.inv(S)
        cov = np.linalg.inv(Ie + Io)
        e.centroid = cov @ (Ie @ e.centroid + Io @ c); e.cov = cov
        if app is not None:
            e.appearance = app if e.appearance is None else 0.8 * e.appearance + 0.2 * app
        e.last_seen_s = max(e.last_seen_s, o.stamp_s); e.n_obs += 1; e.missing_count = 0
        e.observers.add((o.robot_id, o.sensor_id))
        if track: e.tracks.add(track)
        if e.status in ("missing", "provisional"):
            e.status = "active"

    # ------------------------------------------------------------------ main
    def associate(self, o: ObjectObservation, appearance: Optional[np.ndarray] = None) -> Association:
        if not o.measured or o.centroid_m is None:
            return Association(o.obs_id, "not_measured", None, 0.0, [], "no metric geometry (no valid depth)")
        if o.map_frame != self.map_frame:
            return Association(o.obs_id, "not_measured", None, 0.0, [], f"frame {o.map_frame} != {self.map_frame}")
        c = np.asarray(o.centroid_m, float); S = np.asarray(o.covariance_m2, float)
        track = (o.track_namespace, o.local_track_id) if o.track_namespace is not None and o.local_track_id is not None else None
        same = [e for e in self.entities.values() if e.concept == o.concept]
        cands = sorted((self._score(e, c, S, appearance, track) for e in same), key=lambda r: -r["score"])
        gated = [r for r in cands if r["geo_ok"]]
        # appearance veto: a geometric fit with clearly different appearance is not trusted
        gated = [r for r in gated if r["appearance"] is None or r["appearance"] >= self.cfg.appearance_min]
        if gated:
            best = gated[0]
            if len(gated) > 1 and best["score"] - gated[1]["score"] < self.cfg.ambiguity_margin:
                rec = Association(o.obs_id, "unresolved", None, round(best["score"] - gated[1]["score"], 4), gated[:4],
                                  "two or more entities fit within the ambiguity margin; not merged")
                self.events.append({"t": o.stamp_s, "kind": "ambiguous", "obs_id": o.obs_id, "candidates": [g["entity_id"] for g in gated[:4]]})
                return rec
            e = self.entities[best["entity_id"]]
            self._update(e, o, c, S, appearance, track)
            conf = min(1.0, best["score"])
            return Association(o.obs_id, "matched", e.entity_id, round(conf, 4), cands[:4],
                               "geometry gate + appearance" + (" + track continuity" if best["same_track"] else ""))
        # no geometric match. Same per-video track or strong appearance with a remembered entity whose old position is
        # now confirmed empty -> moved. Otherwise a new entity (provisional if a far same-concept entity could be it).
        movers = [r for r in cands if (r["same_track"] or (r["appearance"] is not None and r["appearance"] >= 0.8))
                  and r["dist_m"] >= self.cfg.move_min_m]
        for r in movers:
            e = self.entities[r["entity_id"]]
            confirmed = e.status == "missing" or r["same_track"]
            if confirmed and len(movers) == 1:
                old = e.centroid.copy()
                e.history.append({"t": o.stamp_s, "from": old.round(4).tolist(), "to": c.round(4).tolist()})
                e.centroid = c.copy(); e.cov = S.copy(); e.status = "moved"; e.last_seen_s = o.stamp_s; e.n_obs += 1
                e.missing_count = 0; e.observers.add((o.robot_id, o.sensor_id))
                if track: e.tracks.add(track)
                if appearance is not None: e.appearance = appearance
                self.events.append({"t": o.stamp_s, "kind": "moved", "entity_id": e.entity_id, "from": old.round(4).tolist(),
                                    "to": c.round(4).tolist(), "evidence": "same_track" if r["same_track"] else "old position confirmed empty + appearance"})
                return Association(o.obs_id, "moved", e.entity_id, round(min(1.0, r["score"] + 0.3), 4), cands[:4],
                                   "moved: " + ("same per-video track" if r["same_track"] else "previous position seen empty"))
        eid = self._new_id(o.concept)
        e = Entity(eid, o.concept, c.copy(), S.copy(), appearance, o.stamp_s, o.stamp_s,
                   observers={(o.robot_id, o.sensor_id)}, tracks={track} if track else set())
        if movers:
            e.status = "provisional"; e.possibly_same_as = [r["entity_id"] for r in movers]
        self.entities[eid] = e
        self.events.append({"t": o.stamp_s, "kind": "new_entity", "entity_id": eid, "concept": o.concept,
                            "provisional": bool(movers), "possibly_same_as": e.possibly_same_as})
        return Association(o.obs_id, "new", eid, 0.5 if movers else 0.7, cands[:4],
                           "no entity within the gate" + ("; possible move of " + ",".join(e.possibly_same_as) + " not confirmed" if movers else ""))

    def check_missing(self, frame, concepts_queried, matched_entity_ids) -> List[dict]:
        """For entities of queried concepts that this frame could see clearly but did not match: count a miss.
        Occluded / out-of-view / no-depth positions are NOT evidence of absence."""
        out = []
        for e in self.entities.values():
            if e.concept not in concepts_queried or e.entity_id in matched_entity_ids or e.status == "missing":
                continue
            vis = visibility(frame, e.centroid)
            out.append({"entity_id": e.entity_id, "visibility": vis["status"]})
            if vis["status"] != VISIBLE_CLEAR:
                continue
            e.missing_count += 1
            if e.missing_count >= self.cfg.missing_after:
                e.status = "missing"
                self.events.append({"t": frame.stamp_s, "kind": "missing", "entity_id": e.entity_id,
                                    "last_position": e.centroid.round(4).tolist(), "sensor": f"{frame.robot_id}/{frame.sensor_id}",
                                    "evidence": f"{e.missing_count} clear views without a detection"})
        return out

    def query(self, concept: Optional[str], now_s: float, include_stale: bool = False) -> List[dict]:
        rows = [e.summary(now_s, self.cfg.stale_after_s) for e in self.entities.values() if concept in (None, e.concept)]
        return [r for r in rows if include_stale or r["fresh"]]
