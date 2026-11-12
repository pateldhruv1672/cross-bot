#!/usr/bin/env python
"""Re-run geometry + association offline from a finished run's saved SAM 3 masks (no model, no GPU):
  .venv_crossbot/bin/python tools/perception/replay.py runs/perception/<run> --out runs/perception/<run>_replay [--self-body "robot hand"]
Detections are rebuilt from memory_ingest.jsonl observation records (concept, score, box, per-video track id) and their
mask PNGs; frames are re-read from the original recording through the same adapters. Use it to change association or
geometry settings without repeating SAM 3 inference."""
import argparse
import json
import os
import sys
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
import numpy as np  # noqa: E402

from crossbot.perception import ObjectAssociator, PerceptionPipeline, PipelineConfig  # noqa: E402
from crossbot.perception.adapters.recordings import iter_hal_frames, iter_pilot_frames  # noqa: E402
from crossbot.perception.types import Detection2D  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--out", required=True)
    ap.add_argument("--self-body", default="")
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--memory-ns", default="", help="also ingest into MemoryGraph namespace (test:* / bench:* on the test store)")
    ap.add_argument("--memory-env", default="~/.config/crossbot/neo4j-test.env")
    ap.add_argument("--sim-world-is-map", action="store_true", help="declare the simulator world frame == map (simulation only)")
    a = ap.parse_args()
    import cv2
    summ = json.load(open(os.path.join(a.run, "summary.json")))
    recs = [json.loads(l) for l in open(os.path.join(a.run, "memory_ingest.jsonl"))]
    dets = defaultdict(list)
    for r in recs:
        if r["kind"] != "observation":
            continue
        m = cv2.imread(r["refs"]["mask"], cv2.IMREAD_UNCHANGED) > 0
        key = (r["sensor_id"], r["provenance"]["frame_source"]["idx"])
        dets[key].append(Detection2D(r["concept"], r["score"], tuple(r["box_xyxy"]), m, r["track_namespace"], r["local_track_id"],
                                     r["provenance"].get("segmenter", "sam3-video")))
    frames = []
    cams = sorted({k[0] for k in dets} | set(summ["frames"]))
    if summ["source"] == "hal":
        stride = 1 + min(np.diff(sorted({k[1] for k in dets})) - 1) if len({k[1] for k in dets}) > 1 else 1
        for g in iter_hal_frames(summ["path"], cams, stride=int(stride)):
            frames += g
    else:
        for c in cams:
            frames += list(iter_pilot_frames(summ["path"], c))
    frames.sort(key=lambda f: (f.stamp_s, f.sensor_id))
    prov = dict(summ["provenance"]); prov["replay_of"] = os.path.abspath(a.run)
    sb = tuple(c.strip() for c in a.self_body.split(",") if c.strip())
    pipe = PerceptionPipeline(associator=ObjectAssociator(), cfg=PipelineConfig(out_dir=os.path.abspath(a.out), provenance=prov,
                                                                                 merge_duplicates=not a.no_merge, self_body_concepts=sb))
    n_self = 0
    rows = []
    graph = None; mem = {"sent": 0, "skipped": 0, "unresolved": 0, "views": 0, "frames_rejected": 0, "merges": []}
    bstate = {}
    if a.memory_ns:
        from crossbot.memory.graph import MemoryGraph
        from crossbot.memory.store_neo4j import Neo4jStore
        from crossbot.perception.memory_bridge import ingest_frame_result
        store = Neo4jStore.from_env(os.path.expanduser(a.memory_env)); store.ensure_schema()
        graph = MemoryGraph(store, a.memory_ns)
    for f in frames:
        r = pipe.process(f, summ["concepts"], detections=dets.get((f.sensor_id, f.source["idx"]), []), tag=f"{f.sensor_id}/{f.source['idx']:06d}")
        if graph is not None:
            off = (f.source["wall"] - f.stamp_s) if f.source.get("wall") is not None else None   # recorded capture wall time
            try:
                o = ingest_frame_result(graph, f, r, pipe.assoc, declared_identity=a.sim_world_is_map, clock_offset_s=off, state=bstate)
                mem["merges"] += o.get("merges", [])
                mem["sent"] += o["sent"]; mem["skipped"] += o["skipped"]; mem["unresolved"] += o["unresolved"]; mem["views"] += o["view"] is not None
            except Exception as e:
                mem["frames_rejected"] += 1; mem.setdefault("errors", []).append(f"{f.key}: {type(e).__name__}: {e}"[:300])
        n_self += len(r.get("self_rejected", []))
        rows.append({"cam": f.sensor_id, "idx": f.source["idx"], "stamp_s": f.stamp_s, "decisions": [x.decision for x in r["associations"]]})
    ents = pipe.flush_entities(frames[-1].stamp_s if frames else 0.0)
    out = dict(summ); out.update({"entities": ents, "events": pipe.assoc.events, "rejected": pipe.rejected, "frame_rows": rows,
                                  "replay": {"of": os.path.abspath(a.run), "self_body": sb, "self_rejected": n_self, "merge": not a.no_merge}})
    if graph is not None:
        mem["memory_poses"] = {k: {"position": [round(x, 4) for x in v.position], "std": round(v.std, 4), "n_obs": v.n_obs,
                                   "status": v.status, "observers": v.observers} for k, v in graph.poses.items()}
        mem["namespace"] = a.memory_ns; mem["sim_world_is_map_declared"] = a.sim_world_is_map
        out["memory_ingest"] = mem
        print("MEMORY", json.dumps(mem, default=float)[:3000])
    json.dump(out, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)
    from crossbot.perception.artifacts import entity_digest
    json.dump(entity_digest(ents, memory_namespace=a.memory_ns), open(os.path.join(a.out, "entities.json"), "w"), indent=1, default=float)
    print("REPLAY", a.out, "entities", len(ents), {k: sum(e["kind"] == k for e in pipe.assoc.events) for k in {e["kind"] for e in pipe.assoc.events}}, "self_rejected", n_self)


if __name__ == "__main__":
    main()
