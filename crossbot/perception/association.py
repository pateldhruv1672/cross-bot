"""Explicit object association across views, time and robots.

Per-video SAM 3 track IDs are local (one session, one sensor). They are used as EVIDENCE for continuity, never as
global identities. Global entity IDs are assigned here from geometry (Mahalanobis gate on map-frame centroids with
both covariances) + appearance (colour histogram) + concept agreement. When two entities fit about equally well the
observation stays UNRESOLVED (no merge, candidates recorded). Moves and disappearances are declared only when a
camera could actually see the remembered position (visibility.VISIBLE_CLEAR).

Strategy S6 configurations (docs/strategies/S6.md), selected by AssociationConfig; defaults keep the behaviour above:
  * tracking="persistent" (default): persistent world-frame tracks as described.
  * tracking="stateless": baseline that remembers only the current capture instant (all observations whose stamp lies
    within stateless_window_s of the instant's first stamp). Each instant starts from an empty entity set, and ids are
    per-instant ranks ("<prefix>_<concept>_s00" = first <concept> entity created in this instant), i.e. "the cup" means
    whichever cup is detected now. Nothing survives an instant, so nothing goes missing, moves or is contained.
  * process_noise_m_s > 0 (persistent only, diagnostic): random-walk process noise added to each sensor stream and to
    the gate between updates, so a moving object's estimate follows its observations instead of averaging its whole
    static history. 0 (default) = main's static fusion.
  * containment=True (persistent only): OCC4M-style containment edges (Jedlicki et al. 2026, sec. 2.2 / App. A). An
    unmatched entity whose remembered position is OCCLUDED in a frame in which an entity of a container concept was
    matched within containment_radius_m (planar) gets a directed edge to that container instead of a miss; while
    contained its inferred position is container position + the offset at containment time, kept separate from its last
    independently observed centroid, and it is never counted missing. A same-concept detection that gates on the
    inferred position re-attaches to it (released); a detection elsewhere with matching appearance is a move."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .geometry import CHI2_3_99, mahalanobis2
from .types import ObjectObservation
from .visibility import OCCLUDED, VISIBLE_CLEAR, visibility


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
    max_track_speed_m_s: float = 1.5      # a per-video track that implies a faster jump has switched objects (SAM 3 re-id)
    max_track_gap_s: float = 0.5          # after a longer gap, a reappearing track id is re-identification, not move evidence
    missing_after: int = 2                # VISIBLE_CLEAR non-detections before declaring an entity missing
    stale_after_s: float = 120.0          # freshness for queries
    track_weight: float = 0.25            # bonus for continuing the same per-video track
    size_floor_k: float = 0.35            # entity position floor sigma = k * object size (fusing many surface centroids
                                          # from different views must not shrink below the view-dependent spread)
    # ---- S6 configurations (defaults = main behaviour) ----
    tracking: str = "persistent"          # "persistent" | "stateless" (memory of the current capture instant only)
    stateless_window_s: float = 0.0       # stateless: stamps within this window of the instant's first stamp share it
    containment: bool = False             # OCC4M-style containment edges (persistent tracking only)
    container_concepts: Tuple[str, ...] = ()   # concepts that can contain/cover/support others ("grey cover", "paper cup")
    containment_radius_m: float = 0.11    # OCC4M App. A: disappears beneath a cover within 11 cm (planar distance)
    process_noise_m_s: float = 0.0        # random-walk process noise, m/sqrt(s) (Kalman prediction between updates);
                                          # 0 = main's static fusion (a moving object's estimate lags its observations)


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
    size_m: float = 0.0                               # largest median extent seen (visible-surface size)
    per_sensor: Dict[str, list] = field(default_factory=dict)   # "robot/sensor" -> [centroid, cov] fused within one sensor
    merged_from: List[str] = field(default_factory=list)
    contained_in: Optional[str] = None                # container entity id (containment=True only)
    contain_offset: Optional[np.ndarray] = None       # own centroid - container centroid when the edge was created
    contained_since_s: Optional[float] = None
    sensor_t: Dict[str, float] = field(default_factory=dict)    # last update stamp per sensor stream (process noise)

    def summary(self, now_s: float, stale_after_s: float) -> dict:
        return {"entity_id": self.entity_id, "concept": self.concept, "centroid_m": np.round(self.centroid, 4).tolist(),
                "sigma_m": np.round(np.sqrt(np.diag(self.cov)), 4).tolist(), "first_seen_s": self.first_seen_s,
                "last_seen_s": self.last_seen_s, "age_s": round(now_s - self.last_seen_s, 3),
                "fresh": (now_s - self.last_seen_s) <= stale_after_s, "n_obs": self.n_obs, "status": self.status,
                "observers": sorted("/".join(o) for o in self.observers),
                "tracks": sorted(f"{a}#{b}" for a, b in self.tracks), "possibly_same_as": self.possibly_same_as,
                "size_m": round(self.size_m, 4), "merged_from": self.merged_from, "contained_in": self.contained_in}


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
        if self.cfg.tracking not in ("persistent", "stateless"):
            raise ValueError(f"tracking must be 'persistent' or 'stateless', not {self.cfg.tracking!r}")
        self._instant: Optional[float] = None      # stateless: first stamp of the current capture instant
        self._rank: Dict[str, int] = {}            # stateless: per-concept counter within the instant
        self.map_frame = map_frame
        self.entities: Dict[str, Entity] = {}
        self.events: List[dict] = []
        self._n = itertools.count(1)
        self.id_prefix = id_prefix
        self.co_observed = set()   # frozenset({eid_a, eid_b}): seen as two distinct objects in one frame -> never merged

    # ------------------------------------------------------------------ helpers
    def _new_id(self, concept: str) -> str:
        slug = "".join(ch if ch.isalnum() else "_" for ch in concept.lower()).strip("_")[:24]
        if self.stateless:
            k = self._rank.get(concept, 0); self._rank[concept] = k + 1
            return f"{self.id_prefix}_{slug}_s{k:02d}"
        return f"{self.id_prefix}_{slug}_{next(self._n):04d}"

    @property
    def stateless(self) -> bool:
        return self.cfg.tracking == "stateless"

    @property
    def containment_on(self) -> bool:
        return bool(self.cfg.containment) and not self.stateless

    def begin_frame(self, stamp_s: float) -> None:
        """Called by PerceptionPipeline before each frame. Persistent tracking: no-op. Stateless: a frame outside the
        current instant's window drops every entity (the baseline keeps no memory across instants)."""
        if not self.stateless:
            return
        if self._instant is None or float(stamp_s) - self._instant > self.cfg.stateless_window_s or float(stamp_s) < self._instant:
            self.entities.clear(); self.co_observed = set(); self._rank = {}
            self._instant = float(stamp_s)

    def container_of(self, e: Entity) -> Optional[Entity]:
        if not e.contained_in:
            return None
        cid = self.resolve(e.contained_in)
        return self.entities.get(cid) if cid else None

    def position_of(self, e: Entity) -> np.ndarray:
        """Best current position: the inferred position while contained (container + offset), else the last
        independently observed (fused) centroid."""
        c = self.container_of(e)
        if c is not None and e.contain_offset is not None:
            return c.centroid + e.contain_offset
        return e.centroid

    def _release(self, e: Entity, t: float, why: str) -> None:
        if e.contained_in:
            self.events.append({"t": t, "kind": "released", "entity_id": e.entity_id, "container": self.resolve(e.contained_in) or e.contained_in,
                                "evidence": why})
        e.contained_in = None; e.contain_offset = None; e.contained_since_s = None

    def ecov(self, e: Entity) -> np.ndarray:
        if e.per_sensor:                       # _combine already floors each sensor at the view-dependence scale
            return e.cov
        return e.cov + (self.cfg.size_floor_k * e.size_m) ** 2 * np.eye(3)

    def _q2(self, dt: float) -> float:
        q = float(self.cfg.process_noise_m_s)
        return q * q * max(0.0, float(dt)) if q > 0 else 0.0

    def pcov(self, e: Entity, t: Optional[float] = None) -> np.ndarray:
        """Entity covariance predicted to time t (adds random-walk process noise since the last update; = ecov when
        process_noise_m_s is 0)."""
        P = self.ecov(e)
        if t is not None and self.cfg.process_noise_m_s > 0:
            P = P + self._q2(t - e.last_seen_s) * np.eye(3)
        return P

    def _score(self, e: Entity, c, S, app, track, t: Optional[float] = None) -> dict:
        cont = self.container_of(e) if self.containment_on else None
        if cont is not None:      # contained: score against the inferred position with both uncertainties
            p = self.position_of(e); P = self.pcov(e, t) + self.pcov(cont, t)
            d2 = mahalanobis2(c, S, p, P)
            dist = float(np.linalg.norm(np.asarray(c) - p))
            geo_ok = d2 <= self.cfg.gate_chi2 or float(np.linalg.norm(np.asarray(c)[:2] - p[:2])) <= self.cfg.containment_radius_m
        else:
            d2 = mahalanobis2(c, S, e.centroid, self.pcov(e, t))
            dist = float(np.linalg.norm(np.asarray(c) - e.centroid))
            geo_ok = d2 <= self.cfg.gate_chi2 or dist <= self.cfg.min_gate_floor_m
        sim = hist_similarity(app, e.appearance)
        geo = float(np.exp(-0.5 * min(d2, 50.0)))
        s = geo if sim is None else 0.6 * geo + 0.4 * sim
        same_track = track is not None and track in e.tracks
        if same_track:
            s += self.cfg.track_weight
        r = {"entity_id": e.entity_id, "d2": round(d2, 3), "dist_m": round(dist, 4), "geo_ok": bool(geo_ok),
             "appearance": None if sim is None else round(sim, 3), "same_track": same_track, "score": round(s, 4)}
        if cont is not None:
            r["contained_in"] = cont.entity_id
        return r

    def _combine(self, e: Entity, t: Optional[float] = None) -> None:
        """Fuse within each sensor (information form), then across sensors with each sensor's covariance floored at
        the view-dependence scale: repeated views from one camera share its viewpoint bias and must not outvote other
        cameras (e.g. 60 top-down frames vs 30 side views of one cube)."""
        floor = (self.cfg.size_floor_k * e.size_m) ** 2 * np.eye(3)
        info = np.zeros((3, 3)); vec = np.zeros(3)
        for k, (c, S) in e.per_sensor.items():
            if t is not None and self.cfg.process_noise_m_s > 0:     # older streams count less once the object can move
                S = np.asarray(S, float) + self._q2(t - e.sensor_t.get(k, t)) * np.eye(3)
            I = np.linalg.inv(S + floor); info += I; vec += I @ c
        cov = np.linalg.inv(info)
        e.centroid = cov @ vec
        e.cov = 0.5 * (cov + cov.T) + 1e-8 * np.eye(3)      # already contains the per-sensor view floor

    def _fuse_sensor(self, e: Entity, key: str, c, S, t: Optional[float] = None) -> None:
        if key in e.per_sensor:
            c0, S0 = e.per_sensor[key]
            if t is not None and self.cfg.process_noise_m_s > 0:      # predict the stream to t before the update
                S0 = np.asarray(S0, float) + self._q2(t - e.sensor_t.get(key, t)) * np.eye(3)
            I0, I1 = np.linalg.inv(S0), np.linalg.inv(S)
            cov = np.linalg.inv(I0 + I1)
            e.per_sensor[key] = [cov @ (I0 @ c0 + I1 @ c), cov]
        else:
            e.per_sensor[key] = [np.asarray(c, float).copy(), np.asarray(S, float).copy()]
        if t is not None:
            e.sensor_t[key] = float(t)
        self._combine(e, t)

    def _update(self, e: Entity, o: ObjectObservation, c, S, app, track):
        if o.extent_m is not None:
            e.size_m = max(e.size_m, float(np.median(o.extent_m)))
        self._fuse_sensor(e, f"{o.robot_id}/{o.sensor_id}", c, S, o.stamp_s)
        if app is not None:
            e.appearance = app if e.appearance is None else 0.8 * e.appearance + 0.2 * app
        e.last_seen_s = max(e.last_seen_s, o.stamp_s); e.n_obs += 1; e.missing_count = 0
        e.observers.add((o.robot_id, o.sensor_id))
        if track: e.tracks.add(track)
        if e.contained_in:
            self._release(e, o.stamp_s, f"re-detected near its container ({o.obs_id})")
        if e.status in ("missing", "provisional", "contained"):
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
        cands = sorted((self._score(e, c, S, appearance, track, o.stamp_s) for e in same), key=lambda r: -r["score"])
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
        for r in list(movers):
            e = self.entities[r["entity_id"]]
            jump = r["same_track"] and self._track_jump(e, c, S, o.stamp_s)
            if jump and e.status != "missing":   # look-alikes (identical chairs) defeat appearance; need the old spot seen empty
                self.events.append({"t": o.stamp_s, "kind": "track_jump", "entity_id": e.entity_id, "obs_id": o.obs_id,
                                    "dist_m": round(r["dist_m"], 3), "dt_s": round(o.stamp_s - e.last_seen_s, 3)})
                movers.remove(r); continue
            confirmed = e.status in ("missing", "contained") or r["same_track"]
            if confirmed and len(movers) == 1:
                old = e.centroid.copy()
                e.history.append({"t": o.stamp_s, "from": old.round(4).tolist(), "to": c.round(4).tolist()})
                e.centroid = c.copy(); e.cov = S.copy(); e.status = "moved"; e.last_seen_s = o.stamp_s; e.n_obs += 1
                e.per_sensor = {f"{o.robot_id}/{o.sensor_id}": [c.copy(), S.copy()]}
                e.sensor_t = {f"{o.robot_id}/{o.sensor_id}": float(o.stamp_s)}
                e.missing_count = 0; e.observers.add((o.robot_id, o.sensor_id))
                if track: e.tracks.add(track)
                if appearance is not None: e.appearance = appearance
                if e.contained_in:
                    self._release(e, o.stamp_s, f"re-detected away from its container ({o.obs_id})")
                self.events.append({"t": o.stamp_s, "kind": "moved", "entity_id": e.entity_id, "from": old.round(4).tolist(),
                                    "to": c.round(4).tolist(), "evidence": "same_track" if r["same_track"] else "old position confirmed empty + appearance"})
                return Association(o.obs_id, "moved", e.entity_id, round(min(1.0, r["score"] + 0.3), 4), cands[:4],
                                   "moved: " + ("same per-video track" if r["same_track"] else "previous position seen empty"))
        eid = self._new_id(o.concept)
        e = Entity(eid, o.concept, c.copy(), S.copy(), appearance, o.stamp_s, o.stamp_s,
                   observers={(o.robot_id, o.sensor_id)}, tracks={track} if track else set(),
                   size_m=float(np.median(o.extent_m)) if o.extent_m is not None else 0.0,
                   per_sensor={f"{o.robot_id}/{o.sensor_id}": [c.copy(), S.copy()]},
                   sensor_t={f"{o.robot_id}/{o.sensor_id}": float(o.stamp_s)})
        if movers:
            e.status = "provisional"; e.possibly_same_as = [r["entity_id"] for r in movers]
        self.entities[eid] = e
        self.events.append({"t": o.stamp_s, "kind": "new_entity", "entity_id": eid, "concept": o.concept,
                            "provisional": bool(movers), "possibly_same_as": e.possibly_same_as})
        return Association(o.obs_id, "new", eid, 0.5 if movers else 0.7, cands[:4],
                           "no entity within the gate" + ("; possible move of " + ",".join(e.possibly_same_as) + " not confirmed" if movers else ""))

    def _track_jump(self, e, c, S, t) -> bool:
        """Same per-video track, but either the entity was out of sight longer than max_track_gap_s (the tracker
        re-identified something after a gap; v5 Go2 run: a chair track re-attached to another chair 6 m away after
        4.7 s) or the displacement is faster than any object here moves (beyond 3 sigma of both estimates). Either way
        track continuity is not evidence of a move; the old place must be seen empty instead."""
        gap = float(t) - float(e.last_seen_s)
        if gap > self.cfg.max_track_gap_s:
            return True
        dt = max(gap, 0.1)
        slack = 3.0 * float(np.sqrt(max(np.trace(np.asarray(S)) + np.trace(np.asarray(self.ecov(e))), 0.0)))
        return float(np.linalg.norm(np.asarray(c) - e.centroid)) > self.cfg.max_track_speed_m_s * dt + slack

    def check_missing(self, frame, concepts_queried, matched_entity_ids, frame_obs=()) -> List[dict]:
        """For entities of queried concepts that this frame could see clearly but did not match: count a miss.
        Occluded / out-of-view / no-depth positions are NOT evidence of absence, and neither is a frame with a
        same-concept observation inside the entity's gate (it may have been left unresolved or matched elsewhere)."""
        out = []
        for e in list(self.entities.values()):
            if e.concept not in concepts_queried or e.entity_id in matched_entity_ids or e.status == "missing":
                continue
            if self.containment_on and e.contained_in:
                cont = self.container_of(e)
                out.append({"entity_id": e.entity_id, "visibility": "contained",
                            "container": cont.entity_id if cont is not None else e.contained_in}); continue
            if any(o.concept == e.concept and o.measured and mahalanobis2(o.centroid_m, o.covariance_m2, e.centroid, self.ecov(e)) <= self.cfg.gate_chi2
                   for o in frame_obs):
                out.append({"entity_id": e.entity_id, "visibility": "explained_by_detection"}); continue
            vis = visibility(frame, e.centroid)
            if self.containment_on and vis["status"] in (OCCLUDED, VISIBLE_CLEAR):
                # a tight cover is often within the occlusion depth tolerance of the hidden object's remembered surface
                # point, so VISIBLE_CLEAR here does not prove the place empty when a detected container sits over it
                cont = self._covering_container(e, matched_entity_ids)
                if cont is not None:
                    e.contained_in = cont.entity_id; e.contain_offset = e.centroid - cont.centroid
                    e.contained_since_s = float(frame.stamp_s); e.status = "contained"; e.missing_count = 0
                    self.events.append({"t": frame.stamp_s, "kind": "contained", "entity_id": e.entity_id, "container": cont.entity_id,
                                        "planar_dist_m": round(float(np.linalg.norm(e.centroid[:2] - cont.centroid[:2])), 4),
                                        "sensor": f"{frame.robot_id}/{frame.sensor_id}",
                                        "evidence": "remembered position occluded while a container was detected within the containment radius"})
                    out.append({"entity_id": e.entity_id, "visibility": "contained", "container": cont.entity_id}); continue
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

    def _covering_container(self, e: Entity, matched_entity_ids) -> Optional[Entity]:
        """Nearest (planar) container-concept entity matched in this frame within containment_radius_m of e."""
        best, bd = None, None
        for cid in matched_entity_ids:
            c = self.entities.get(self.resolve(cid) or cid)
            if c is None or c.entity_id == e.entity_id or c.concept not in self.cfg.container_concepts or c.concept == e.concept:
                continue
            if c.contained_in == e.entity_id:       # never form a containment cycle
                continue
            if c.centroid[2] + 0.5 * c.size_m < e.centroid[2]:   # the container must reach the object's height ("beneath")
                continue
            d = float(np.linalg.norm(e.centroid[:2] - c.centroid[:2]))
            if d <= self.cfg.containment_radius_m and (bd is None or d < bd):
                best, bd = c, d
        return best

    def note_frame(self, entity_ids) -> None:
        """Entities matched to distinct detections in one frame are distinct objects."""
        ids = sorted({x for x in entity_ids if x})
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                self.co_observed.add(frozenset((ids[i], ids[j])))

    def merge_duplicates(self, now_s: float) -> List[dict]:
        """Merge same-concept entities that are statistically the same place, look alike and were never seen as two
        objects in one frame (typically one object first seen from two very different viewpoints)."""
        merged = []
        changed = True
        while changed:
            changed = False
            ents = sorted(self.entities.values(), key=lambda e: e.first_seen_s)
            for i, A in enumerate(ents):
                for B in ents[i + 1:]:
                    if A.concept != B.concept or frozenset((A.entity_id, B.entity_id)) in self.co_observed:
                        continue
                    d2 = mahalanobis2(A.centroid, self.ecov(A), B.centroid, self.ecov(B))
                    sim = hist_similarity(A.appearance, B.appearance)
                    if d2 > self.cfg.gate_chi2 or (sim is not None and sim < self.cfg.appearance_min):
                        continue
                    A.size_m = max(A.size_m, B.size_m)
                    if A.per_sensor or B.per_sensor:
                        for k, (cb, Sb) in B.per_sensor.items():
                            self._fuse_sensor(A, k, cb, Sb)
                            if k in B.sensor_t:
                                A.sensor_t[k] = max(A.sensor_t.get(k, B.sensor_t[k]), B.sensor_t[k])
                    else:
                        Ia, Ib = np.linalg.inv(A.cov), np.linalg.inv(B.cov)
                        cov = np.linalg.inv(Ia + Ib)
                        A.centroid = cov @ (Ia @ A.centroid + Ib @ B.centroid); A.cov = cov
                    A.n_obs += B.n_obs; A.observers |= B.observers; A.tracks |= B.tracks
                    A.last_seen_s = max(A.last_seen_s, B.last_seen_s); A.size_m = max(A.size_m, B.size_m)
                    A.merged_from.append(B.entity_id); A.missing_count = 0
                    if A.status == "missing" or B.status != "missing":
                        A.status = "active" if B.status != "missing" else A.status
                    self.co_observed = {frozenset(A.entity_id if x == B.entity_id else x for x in p) for p in self.co_observed}
                    if B.contained_in and not A.contained_in and A.status != "active":
                        A.contained_in, A.contain_offset, A.contained_since_s = B.contained_in, B.contain_offset, B.contained_since_s
                    del self.entities[B.entity_id]
                    ev = {"t": now_s, "kind": "merged", "entity_id": A.entity_id, "merged": B.entity_id, "d2": round(d2, 3),
                          "appearance": None if sim is None else round(sim, 3), "evidence": "same place within gate, never co-observed"}
                    self.events.append(ev); merged.append(ev); changed = True
                    break
                if changed:
                    break
        return merged

    def resolve(self, entity_id: str) -> Optional[str]:
        """Follow merges: the current entity id for an id that may have been merged away."""
        if entity_id in self.entities:
            return entity_id
        for e in self.entities.values():
            if entity_id in e.merged_from:
                return e.entity_id
        return None

    def query(self, concept: Optional[str], now_s: float, include_stale: bool = False) -> List[dict]:
        rows = []
        for e in self.entities.values():
            if concept not in (None, e.concept):
                continue
            r = e.summary(now_s, self.cfg.stale_after_s)
            contained = self.containment_on and self.container_of(e) is not None
            r["position_m"] = np.round(self.position_of(e), 4).tolist() if contained else r["centroid_m"]
            r["location_source"] = "containment" if contained else "observed"
            rows.append(r)
        return [r for r in rows if include_stale or r["fresh"]]
