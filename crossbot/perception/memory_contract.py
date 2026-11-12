"""Portable memory-ingest records (schema crossbot-perception/memory-ingest-v1) for the graph memory
(crossbot/memory, Neo4j: graph + HNSW vectors + cartesian-3d points). This module only EXPORTS JSON lines; the memory
workstream owns embeddings, vector indexes and the database. No direct database access here.

Record kinds (one JSON object per line):
  observation  immutable measured observation (ObjectObservation.to_record()) + association decision
  entity       current hypothesis for a stable object id (mutable in memory; versioned by updated_at_s)
  event        moved | missing | new_entity | ambiguous
Edges are implied by ids: observation.entity_id -[OBSERVATION_OF {confidence, decision}]-> entity;
observation.robot_id/sensor_id -[OBSERVED_BY]->; unresolved observations carry candidate_entity_ids
-[CANDIDATE_FOR {score}]-> (never merged). point = {"crs": "cartesian-3d", "frame": map_frame, "x","y","z"} in metres
maps to Neo4j point({x, y, z, crs: 'cartesian-3d'}) in the shared map frame only."""
from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional

INGEST_SCHEMA = "crossbot-perception/memory-ingest-v1"
REQUIRED = {"observation": ["obs_id", "robot_id", "sensor_id", "stamp_s", "clock", "map_frame", "concept", "measured", "provenance", "decision"],
            "entity": ["entity_id", "concept", "status", "last_seen_s", "map_frame"],
            "event": ["kind", "t"]}


def _point(xyz, frame):
    return None if xyz is None else {"crs": "cartesian-3d", "frame": frame, "x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2])}


def observation_record(obs, assoc) -> Dict[str, Any]:
    r = obs.to_record()
    r.update({"kind": "observation", "ingest_schema": INGEST_SCHEMA, "point": _point(obs.centroid_m, obs.map_frame),
              "decision": assoc.decision, "entity_id": assoc.entity_id, "association_confidence": assoc.confidence,
              "association_reason": assoc.reason,
              "candidate_entity_ids": [c["entity_id"] for c in assoc.candidates] if assoc.decision == "unresolved" else [],
              "candidates": assoc.candidates,
              "text": f"{obs.concept} seen by {obs.robot_id}/{obs.sensor_id} at t={obs.stamp_s:.2f}s ({obs.clock})"
                      + (f" at {obs.map_frame} ({obs.centroid_m[0]:.2f}, {obs.centroid_m[1]:.2f}, {obs.centroid_m[2]:.2f}) m" if obs.centroid_m else " (no metric depth)")})
    return r


def entity_record(summary: Dict[str, Any], map_frame: str, now_s: float) -> Dict[str, Any]:
    r = dict(summary)
    r.update({"kind": "entity", "ingest_schema": INGEST_SCHEMA, "map_frame": map_frame, "updated_at_s": now_s,
              "point": _point(summary.get("centroid_m"), map_frame), "source": "measured perception (not authored prior)",
              "text": f"{summary['concept']} ({summary['entity_id']}), status {summary['status']}"})
    return r


def event_record(ev: Dict[str, Any]) -> Dict[str, Any]:
    r = dict(ev); r.update({"ingest_schema": INGEST_SCHEMA}); r.setdefault("event_kind", ev.get("kind")); r["kind"] = "event"
    r["t"] = ev.get("t"); r["what"] = ev.get("kind")
    return r


def validate(rec: Dict[str, Any]) -> List[str]:
    errs = []
    k = rec.get("kind")
    if k not in REQUIRED:
        return [f"unknown kind {k}"]
    for f in REQUIRED[k]:
        if f not in rec:
            errs.append(f"{k}: missing {f}")
    if k == "observation":
        if rec.get("measured") and rec.get("point") is None:
            errs.append("measured observation without point")
        if rec.get("decision") == "unresolved" and rec.get("entity_id"):
            errs.append("unresolved observation must not carry an entity_id")
    return errs


def write_jsonl(path: str, records: Iterable[Dict[str, Any]]) -> int:
    n = 0
    with open(path, "a", encoding="utf-8") as f:
        for r in records:
            e = validate(r)
            if e:
                raise ValueError("; ".join(e))
            f.write(json.dumps(r, default=float) + "\n"); n += 1
    return n
