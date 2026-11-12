#!/usr/bin/env python
"""Run the SAM 3 perception pipeline on recorded RGB-D episodes (read only).

  env -u PYTHONPATH ~/Dhruv/envs/sam3/bin/python tools/perception/run_recorded.py --source hal \
      --path ~/Dhruv/sim_bridge/datasets/raw/ep_20261111_174308_demo_pilot --stride 5 --concepts "red cube,table" --out runs/perception/x

Per camera sequence and concept: official SAM 3 video predictor (text prompt on the first frame, propagate both
ways) -> per-video tracks; then per frame: metric geometry, observations, association (shared across cameras and
robots), missing checks, artifacts and memory_ingest.jsonl. Also times the SAM 3 image model on a few frames.
Never reads simulator truth (tools/perception/eval_recorded.py does that, afterwards)."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

from crossbot.perception import ObjectAssociator, PerceptionPipeline, PipelineConfig  # noqa: E402
from crossbot.perception.adapters.recordings import iter_hal_frames, iter_pilot_frames  # noqa: E402


def git_rev(path):
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["hal", "pilot"], required=True)
    ap.add_argument("--path", required=True)
    ap.add_argument("--cams", default="")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=400)
    ap.add_argument("--concepts", required=True, help="comma separated text concepts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--image-latency-frames", type=int, default=5)
    ap.add_argument("--video-thresh", type=float, default=0.5)
    ap.add_argument("--min-score", type=float, default=0.4)
    a = ap.parse_args()
    import cv2
    import torch
    from crossbot.perception.segmenter_sam3 import Sam3ImageSegmenter, Sam3VideoTracker

    concepts = [c.strip() for c in a.concepts.split(",") if c.strip()]
    path = os.path.expanduser(a.path)
    out = os.path.abspath(a.out)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    # ------------------------------------------------------------ load frames (read only)
    seqs = {}
    if a.source == "hal":
        cams = [c for c in a.cams.split(",") if c] or ["left_wrist", "right_wrist", "bird_eye"]
        for group in iter_hal_frames(path, cams, stride=a.stride):
            for f in group:
                seqs.setdefault(f.sensor_id, []).append(f)
    else:
        cams = [c for c in a.cams.split(",") if c] or ["g1_head_d435i"]
        for c in cams:
            seqs[c] = list(iter_pilot_frames(path, c, stride=a.stride))
    seqs = {k: v[:a.max_frames] for k, v in seqs.items() if v}
    print("FRAMES", {k: len(v) for k, v in seqs.items()}, flush=True)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    tracker = Sam3VideoTracker()
    load_video_s = time.time() - t0
    prov = {"sam3_code": git_rev(os.path.expanduser("~/Dhruv/third_party/sam3")), "sam3_weights": "facebook/sam3@3c879f3 sam3.pt",
            "crossbot_commit": git_rev(REPO), "segmenter_mode": "sam3 video predictor (text prompt, propagate both)"}
    pipe = PerceptionPipeline(associator=ObjectAssociator(), cfg=PipelineConfig(out_dir=out, provenance=prov, min_score=a.min_score))
    # ------------------------------------------------------------ SAM 3 video tracks per camera and concept
    dets = {}   # (cam, frame_pos) -> [Detection2D]
    track_lat = []
    for cam, frames in seqs.items():
        jdir = os.path.join("/tmp", "crossbot_sam3_frames", os.path.basename(out), cam)
        shutil.rmtree(jdir, ignore_errors=True); os.makedirs(jdir)
        for i, f in enumerate(frames):
            cv2.imwrite(os.path.join(jdir, f"{i:05d}.jpg"), f.rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        seq = f"{os.path.basename(path.rstrip('/'))}:{cam}"
        for c in concepts:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                res = tracker.track(jdir, c, seq, prompt_frame=0, thresh=a.video_thresh)
            track_lat.append(tracker.latency[-1])
            for fi, ds in res.items():
                dets.setdefault((cam, fi), []).extend(ds)
            print("TRACK", cam, c, {"frames_with_dets": sum(1 for v in res.values() if v),
                                    "track_ids": sorted({d.local_track_id for v in res.values() for d in v})},
                  round(tracker.latency[-1]["total_s"], 1), "s", flush=True)
        shutil.rmtree(jdir, ignore_errors=True)
    peak_video_gb = torch.cuda.max_memory_allocated() / 1e9
    # ------------------------------------------------------------ pipeline in capture-time order across cameras
    order = sorted(((f.stamp_s, cam, i) for cam, fr in seqs.items() for i, f in enumerate(fr)))
    frame_rows = []
    tp = time.time()
    for st, cam, i in order:
        f = seqs[cam][i]
        r = pipe.process(f, concepts, detections=dets.get((cam, i), []), tag=f"{cam}/{i:05d}")
        frame_rows.append({"cam": cam, "pos": i, "stamp_s": st, "idx": f.source.get("idx"), "rejected": r["rejected"],
                           "n_det": len(r["observations"]), "dir": r.get("dir"),
                           "decisions": [x.decision for x in r["associations"]],
                           "visibility": r.get("visibility", [])})
    geo_s = time.time() - tp
    ents = pipe.flush_entities(order[-1][0] if order else 0.0)
    # ------------------------------------------------------------ single-image latency (official image model)
    del tracker; torch.cuda.empty_cache()
    img = Sam3ImageSegmenter()
    lat = []
    some = [f for fr in seqs.values() for f in fr[:: max(1, len(fr) // max(1, a.image_latency_frames))]][: a.image_latency_frames]
    for f in some:
        img.segment(f.rgb, concepts)
    lat = img.latency
    summary = {"source": a.source, "path": path, "concepts": concepts, "frames": {k: len(v) for k, v in seqs.items()},
               "provenance": prov, "video_model_load_s": round(load_video_s, 1), "image_model_load_s": round(img.load_s, 1),
               "video_tracking": track_lat, "pipeline_geometry_s_per_frame": round(geo_s / max(1, len(order)), 4),
               "image_latency": {"n": len(lat), "first_s": lat[0]["total_s"] if lat else None,
                                 "median_total_s": float(np.median([x["total_s"] for x in lat[1:]])) if len(lat) > 1 else None,
                                 "median_encode_s": float(np.median([x["encode_s"] for x in lat[1:]])) if len(lat) > 1 else None,
                                 "n_concepts": len(concepts)},
               "gpu_peak_gb": {"video": round(peak_video_gb, 2), "overall": round(torch.cuda.max_memory_allocated() / 1e9, 2)},
               "entities": ents, "events": pipe.assoc.events, "rejected": pipe.rejected, "frame_rows": frame_rows,
               "gpu": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
               "torch": torch.__version__}
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    from crossbot.perception.artifacts import entity_digest
    with open(os.path.join(out, "entities.json"), "w") as fh:
        json.dump(entity_digest(ents), fh, indent=1, default=float)
    print("DONE", out, "entities", len(ents), "events", len(pipe.assoc.events), flush=True)


if __name__ == "__main__":
    main()
