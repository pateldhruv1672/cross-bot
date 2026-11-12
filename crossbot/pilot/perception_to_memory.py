"""Perception -> memory glue: feed crossbot-perception/memory-ingest-v1 observation records (crossbot/perception/
memory_contract.py, <run>/memory_ingest.jsonl) into the graph memory (crossbot.memory.graph.MemoryGraph
.ingest_observation, contract crossbot/memory/spatial.py). Neither side is changed; this module only translates and
refuses what does not fit.

Translation rules
  * only ``kind == 'observation'`` with ``measured`` true and a centroid; ``not_measured`` and self-body records are
    skipped (counted).
  * frames: the record's ``map_frame`` must be declared equal to memory's ``map`` by the caller via ``frame_alias``
    (for the coffee lab the lab/world frame is the Nav2 map frame). Nothing is assumed silently.
  * clocks: memory requires unix seconds. ``clock == 'sim'`` stamps are mapped with an explicit ``sim_epoch_unix``
    (unix time of sim t = 0, e.g. the pilot's meta.created_wall); without it sim records are refused. The original
    clock and stamp go into the evidence list.
  * identity: decision matched/new/moved -> entity_id with association_confidence as identity_confidence;
    unresolved -> no entity id (memory keeps a candidate, never merges).
  * uncertainty: covariance_m2 (3x3) is passed through; records without it are refused.
  * provenance: the pose source of the camera pose (e.g. simulator link pose, not an estimated localization) is kept
    in the evidence so a localization benchmark can exclude it.
"""
from __future__ import annotations

import json
from typing import Dict, Iterable, Optional


def iter_records(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def to_memory_observation(rec: dict, *, frame_alias: Dict[str, str], sim_epoch_unix: Optional[float] = None):
    """Returns (ObjectObservation or None, reason)."""
    from crossbot.memory import spatial as S
    if rec.get("kind") != "observation":
        return None, f"kind {rec.get('kind')}"
    if rec.get("decision") == "self_body":
        return None, "self_body"
    if not rec.get("measured") or rec.get("centroid_m") is None:
        return None, "not_measured"
    frame = frame_alias.get(rec.get("map_frame"))
    if frame != S.MAP_FRAME:
        return None, f"frame {rec.get('map_frame')!r} not declared equal to {S.MAP_FRAME!r}"
    clock, stamp = rec.get("clock"), float(rec["stamp_s"])
    if clock == "sim":
        if sim_epoch_unix is None:
            return None, "sim clock without sim_epoch_unix"
        unix = float(sim_epoch_unix) + stamp
    elif clock in ("wall", "ros") and stamp > 1e8:
        unix = stamp
    else:
        return None, f"clock {clock!r} stamp {stamp} is not unix time"
    cov = rec.get("covariance_m2")
    if cov is None:
        return None, "no covariance"
    prov = rec.get("provenance") or {}
    decision = rec.get("decision")
    eid = rec.get("entity_id") if decision in ("matched", "new", "moved") else None
    evidence = [rec["obs_id"], f"clock={clock}:{stamp}", f"pose_source={prov.get('pose_source', 'unknown')}"]
    obs = S.ObjectObservation(robot=rec["robot_id"], sensor=rec["sensor_id"], stamp=unix, frame_id=S.MAP_FRAME,
                              position=[float(v) for v in rec["centroid_m"]], label=rec["concept"], score=float(rec.get("score", 1.0)),
                              covariance=[float(v) for row in cov for v in row], extent=[float(v) for v in rec["extent_m"]] if rec.get("extent_m") else None,
                              track_id=f"{rec.get('track_namespace')}:{rec.get('local_track_id')}" if rec.get("local_track_id") is not None else None,
                              entity_id=eid, identity_confidence=float(rec.get("association_confidence") or 0.0) if eid else 0.0,
                              evidence=evidence, model=str(prov.get("segmenter") or prov.get("model") or "perception"))
    return obs, "ok"


def ingest(graph, records: Iterable[dict], *, frame_alias: Dict[str, str], sim_epoch_unix: Optional[float] = None) -> dict:
    out = {"ingested": 0, "skipped": {}, "errors": [], "entities": []}
    for rec in records:
        obs, why = to_memory_observation(rec, frame_alias=frame_alias, sim_epoch_unix=sim_epoch_unix)
        if obs is None:
            out["skipped"][why] = out["skipped"].get(why, 0) + 1
            continue
        try:
            r = graph.ingest_observation(obs)
            out["ingested"] += 1
            out["entities"].append(r["entity"])
        except Exception as e:
            out["errors"].append(f"{rec.get('obs_id')}: {type(e).__name__}: {e}")
    return out
