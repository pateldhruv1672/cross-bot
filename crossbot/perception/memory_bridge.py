"""Perception -> graph memory bridge (crossbot/memory/spatial.py + MemoryGraph on Neo4j, owned by the memory
workstream). Converts measured perception results into spatial.ObjectObservation / ViewObservation and calls
MemoryGraph.ingest_observation / ingest_view. Rules:
  * only measured observations with metric depth are sent (RGB-only / no-depth / self-body never become poses);
  * the observation frame (e.g. sim "world") reaches "map" only through an explicit, stamped Transform; the identity
    world->map is used only when the caller declares it (simulation) - never assumed;
  * entity ids go through only for resolved decisions (matched/new/moved, after merges); UNRESOLVED observations are
    sent without an entity id so memory keeps them as separate candidates and never merges them;
  * covariance is the full 3x3 (including view dependence); independent_std is the per-view measurement noise only
    (measurement_sigma_m), so memory's per-sensor fusion treats the rest as viewpoint bias shared by a stream;
  * perception merges (B is A) go to MemoryGraph.merge_entities, which pools poses and retires B;
  * source is always "perception" (layout priors use "layout").
The memory package is imported lazily so crossbot.perception stays importable without the neo4j driver."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

from .types import FrameRejected, ObjectObservation, RGBDFrame

RESOLVED = ("matched", "new", "moved")
# perception concept -> memory entity_type. Memory tracks "person" as a dynamic class (last-seen pose over a short
# window, never "missing"; memory PR #35); every other concept is a static "object".
ENTITY_TYPES = {"person": "person"}


def entity_type_of(concept: str) -> str:
    return ENTITY_TYPES.get(concept, "object")
MODEL = "sam3@facebook/sam3:3c879f3+code:f92a5ef"


def _S():
    from crossbot.memory import spatial as S
    return S


def frame_transform(source_frame: str, stamp: float, T_map_source=None, declared_identity: bool = False):
    """Stamped map<-source transform. Raises FrameRejected when neither a transform nor an explicit identity
    declaration is given."""
    S = _S()
    if source_frame == S.MAP_FRAME:
        return None
    if T_map_source is None and not declared_identity:
        raise FrameRejected(f"no stamped transform map<-{source_frame} at {stamp}; refusing to assume one")
    M = np.eye(4) if T_map_source is None else np.asarray(T_map_source, float)
    return S.Transform(S.MAP_FRAME, source_frame, M.tolist(), float(stamp))


def unix_stamp(stamp_s: float, clock: str, clock_offset_s: Optional[float]) -> float:
    """Memory stores unix seconds. ros/wall stamps already are; sim stamps need the recording's explicit
    sim->wall offset (e.g. from index wall - sim_t). Never guessed."""
    if clock in ("ros", "wall"):
        return float(stamp_s)
    if clock_offset_s is None:
        raise FrameRejected(f"{clock} clock stamp {stamp_s} needs an explicit clock_offset_s to become unix time")
    return float(stamp_s) + float(clock_offset_s)


PRIVILEGED_MARKERS = ("ground_truth", "truth", "privileged", "layout", "usd", "prim", "oracle", "sim_state", "authored")


def privileged_marker(obs: ObjectObservation) -> Optional[str]:
    """A perception record whose provenance names simulator truth / authored layout is NOT a perception observation:
    it is refused here instead of being written to memory as source 'perception' (no relabelling)."""
    prov = dict(obs.provenance or ())
    for k in ("source", "kind", "frame_source", "segmenter"):
        v = str(prov.get(k, "")).lower()
        if v and any(m in v for m in PRIVILEGED_MARKERS):
            return f"{k}={prov.get(k)!r}"
    if "privileged" in str(getattr(obs, "sensor_id", "")).lower() or prov.get("privileged"):
        return "flagged privileged"
    return None


def to_spatial(obs: ObjectObservation, decision: str, entity_id: Optional[str], confidence: float, model: str = MODEL,
               stamp: Optional[float] = None):
    if not obs.measured or obs.centroid_m is None or decision not in RESOLVED + ("unresolved",):
        return None
    if privileged_marker(obs):
        return None
    S = _S()
    cov = np.asarray(obs.covariance_m2, float).reshape(-1).tolist()
    return S.ObjectObservation(robot=obs.robot_id, sensor=obs.sensor_id, stamp=float(obs.stamp_s if stamp is None else stamp), frame_id=obs.map_frame,
                               position=[float(v) for v in obs.centroid_m], label=obs.concept, score=float(obs.score),
                               covariance=cov, extent=list(obs.extent_m) if obs.extent_m else None,
                               track_id=(f"{obs.track_namespace}#{obs.local_track_id}" if obs.track_namespace is not None else None),
                               entity_id=entity_id if decision in RESOLVED else None,
                               identity_confidence=float(confidence) if decision in RESOLVED else 0.0,
                               evidence=[obs.obs_id] + [p for k, p in obs.refs if k == "mask"], model=model, source="perception",
                               independent_std=_independent_std(obs))


def _independent_std(obs: ObjectObservation):
    """Per-view random noise for memory fusion: measurement_sigma_m (scalar or per-axis), capped by the total
    position uncertainty so memory never rejects it. None when perception did not measure it."""
    s = getattr(obs, "measurement_sigma_m", None)
    if s is None:
        return None
    s = np.atleast_1d(np.asarray(s, float))
    tot = np.sqrt(np.clip(np.diag(np.asarray(obs.covariance_m2, float).reshape(3, 3)), 0, None))
    s = np.minimum(np.broadcast_to(s, (3,)) if s.size == 1 else s, tot)
    return [float(v) for v in s]


def view_of(frame: RGBDFrame, seen: List[str], occluded: List[str], stamp: Optional[float] = None):
    S = _S()
    K = frame.intrinsics
    T = np.asarray(frame.T_map_optical, float)
    return S.ViewObservation(robot=frame.robot_id, sensor=frame.sensor_id, stamp=float(frame.stamp_s if stamp is None else stamp), frame_id=frame.map_frame,
                             camera_position=T[:3, 3].tolist(), camera_orientation=S.R_to_quat(T[:3, :3]),
                             hfov_deg=math.degrees(2 * math.atan(K.width / (2 * K.fx))),
                             vfov_deg=math.degrees(2 * math.atan(K.height / (2 * K.fy))),
                             max_range_m=float(frame.depth_model.max_m), min_range_m=float(frame.depth_model.min_m),
                             seen_entity_ids=sorted(set(seen)), occluded_entity_ids=sorted(set(occluded)))


def ingest_frame_result(graph, frame: RGBDFrame, result: Dict[str, Any], associator, T_map_frame=None,
                        declared_identity: bool = False, model: str = MODEL, send_view: bool = True,
                        clock_offset_s: Optional[float] = None, state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Send one processed frame (PerceptionPipeline.process output) to MemoryGraph. Pass the same `state` dict on
    every call so perception merges (entity B is entity A) are forwarded once as a same_as fact + alias."""
    out = {"sent": 0, "skipped": 0, "unresolved": 0, "view": None, "results": []}
    if result.get("rejected"):
        out["skipped"] = len(result.get("observations", [])); return out
    ts = unix_stamp(frame.stamp_s, frame.clock, clock_offset_s)
    tf = frame_transform(frame.map_frame, ts, T_map_frame, declared_identity)
    seen = []
    for o, a in zip(result["observations"], result["associations"]):
        eid = associator.resolve(a.entity_id) if a.entity_id else None
        so = to_spatial(o, a.decision, eid, a.confidence, model, stamp=ts)
        if so is None:
            out["skipped"] += 1; continue
        out["unresolved"] += a.decision == "unresolved"
        out["results"].append(graph.ingest_observation(so, transform=tf, entity_type=entity_type_of(o.concept)))
        out["sent"] += 1
        if eid:
            seen.append(eid)
    if state is not None:
        out["merges"] = forward_merges(graph, associator, state, ts)
        if any(ev.get("kind") in ("contained", "released") for ev in associator.events[state.get("cont_idx", 0):]) or state.get("pending_containment"):
            out["containment"] = forward_containment(graph, associator, state, ts, robot=frame.robot_id)
        else:
            state["cont_idx"] = len(associator.events)
    if send_view and frame.depth_m is not None:
        # contained entities (S6 containment) are hidden by their container: not evidence of absence
        occl = [v["entity_id"] for v in result.get("visibility", []) if v.get("visibility") in ("occluded", "contained")]
        seen += [v["entity_id"] for v in result.get("visibility", []) if v.get("visibility") == "explained_by_detection"]
        resolved = [associator.resolve(x) for x in seen]
        out["view"] = graph.ingest_view(view_of(frame, [x for x in resolved if x], [associator.resolve(x) or x for x in occl], ts), transform=tf)
    return out


def forward_merges(graph, associator, state: Dict[str, Any], stamp: float) -> List[str]:
    """Forward perception merges (entity B is entity A) to memory once each via MemoryGraph.merge_entities: identity
    (same_as fact + alias, later ids redirected), pooled pose, B marked 'merged' (never 'missing'). A merge whose
    entities memory has not seen yet (all their observations were unresolved) is left pending and retried later."""
    sent = []
    evs = associator.events
    pending = state.setdefault("pending_merges", [])
    for ev in evs[state.get("ev_idx", 0):]:
        if ev.get("kind") == "merged":
            pending.append(ev)
    state["ev_idx"] = len(evs)
    still = []
    for ev in pending:
        a, bb = associator.resolve(ev["entity_id"]), ev["merged"]
        ents = getattr(graph, "entities", {})
        if a not in ents or bb not in ents:
            still.append(ev); continue
        r = graph.merge_entities(a, bb, stamp, observer="perception", source="perception", confidence=0.9,
                                 evidence=[f"perception merge d2={ev.get('d2')} appearance={ev.get('appearance')}"])
        sent.append(f"{bb}->{a}" + ("" if r.get("merged", True) else " (already same)"))
    state["pending_merges"] = still
    return sent


def forward_containment(graph, associator, state: Dict[str, Any], stamp: float, robot: str = "perception") -> List[str]:
    """Forward S6 containment edges (associator events 'contained' / 'released', only produced with
    AssociationConfig.containment=True) to memory as the functional relational fact `inside` (entity inside/under its
    container), and close it on release. An edge naming an entity memory has not seen yet stays pending."""
    sent = []
    evs = associator.events
    pending = state.setdefault("pending_containment", [])
    for ev in evs[state.get("cont_idx", 0):]:
        if ev.get("kind") in ("contained", "released"):
            pending.append(ev)
    state["cont_idx"] = len(evs)
    ents = getattr(graph, "entities", {})
    still = []
    for ev in pending:
        child, cont = associator.resolve(ev["entity_id"]) or ev["entity_id"], associator.resolve(ev["container"]) or ev["container"]
        if child not in ents or cont not in ents:
            still.append(ev); continue
        if ev["kind"] == "contained":
            f = graph.assert_fact(child, "inside", cont, stamp, observer=robot, source="perception", confidence=0.7,
                                  evidence=[f"perception containment: {ev.get('evidence', '')}"],
                                  capability_context={"inferred": True, "planar_dist_m": ev.get("planar_dist_m")})
            sent.append(f"{child} inside {cont} ({f.id})")
        else:
            cur = graph.current(child, "inside")
            if cur is not None and cur.valid_to is None:
                graph.retract(cur.id, stamp)
                sent.append(f"{child} released from {cont}")
    state["pending_containment"] = still
    return sent
