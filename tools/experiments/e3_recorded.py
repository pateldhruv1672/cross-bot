#!/usr/bin/env python
"""E3 / S6 on recorded simulation data (crossbot-episode/v1 multitable episodes, Isaac Sim + cuRobo expert).

  segment : SAM 3 image model (shared server tools/perception/sam3_server.py on 127.0.0.1:18741, one request at a time)
            on every kept frame; detections cached once so every condition sees IDENTICAL detections.
  evaluate: per episode x condition x camera set, the real pipeline (crossbot-episode adapter -> measure_object ->
            ObjectAssociator(condition)) on the cached detections; scored against simulator object poses
            (steps.jsonl object_pose = cup, lid.pose = lid). Simulator truth is read ONLY by score_* here and never
            reaches the pipeline. Evidence class: "recorded sim data (Isaac, privileged GT for scoring only)".

Usage (Spark):
  python tools/experiments/e3_recorded.py segment  --episodes configs/experiments/e3_recorded_episodes.json --split dev --cache <dir>
  python tools/experiments/e3_recorded.py evaluate --episodes ... --split dev --cache <dir> --out <dir>"""
import argparse
import hashlib
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
import numpy as np  # noqa: E402

from crossbot.experiments.e3_object_memory import (CONDITIONS, aggregate, condition_config, score_episode,  # noqa: E402
                                                    snapshot, _instrument, PRA_TOL_M)
from crossbot.perception import Detection2D, ObjectAssociator, PerceptionPipeline, PipelineConfig  # noqa: E402
from crossbot.perception.adapters.recordings import iter_episode_frames  # noqa: E402
from crossbot.perception.visibility import VISIBLE_CLEAR, OUT_OF_VIEW, OUT_OF_RANGE, visibility  # noqa: E402

CAMSETS = {"all": ("left_wrist", "right_wrist", "bird_eye"), "wrist_only": ("left_wrist", "right_wrist")}


def load_plan(path):
    return json.load(open(path))


def ep_dirs(plan, split):
    return [os.path.expanduser(os.path.join(plan["root"], e)) for e in plan["splits"][split]]


def cache_path(cache, ep, i, cam):
    key = os.path.relpath(ep, os.path.expanduser("~")).replace("/", "__")
    return os.path.join(cache, key, f"{i:06d}_{cam}.npz")


class Sam3Server:
    """Minimal client for tools/perception/sam3_server.py (protocol: {"rgb", "concepts"} -> {"dets", "latency_s"})."""
    def __init__(self, port, key_file):
        from multiprocessing.connection import Client
        key = open(os.path.expanduser(key_file)).read().strip().split("=")[-1].strip().encode()
        self.conn = Client(("127.0.0.1", port), authkey=key)
        self.conn.send("ping")
        assert self.conn.recv() == "pong"

    def segment(self, rgb, concepts):
        self.conn.send({"rgb": np.ascontiguousarray(rgb[..., :3], np.uint8), "concepts": list(concepts)})
        r = self.conn.recv()
        if "error" in r:
            raise RuntimeError("SAM 3 server: " + r["error"])
        return r


def cmd_segment(a):
    plan = load_plan(a.episodes)
    srv = Sam3Server(a.port, a.key_file)
    n = 0; t0 = time.time(); lat = []
    for ep in ep_dirs(plan, a.split):
        for frames in iter_episode_frames(ep, CAMSETS["all"], stride=plan["stride"]):
            for f in frames:
                p = cache_path(a.cache, ep, f.source["idx"], f.sensor_id)
                if os.path.exists(p):
                    continue
                os.makedirs(os.path.dirname(p), exist_ok=True)
                r = srv.segment(f.rgb, plan["concepts"])
                lat.append(r["latency_s"])
                meta = [{"concept": d["concept"], "score": float(d["score"]), "box_xyxy": [float(v) for v in d["box_xyxy"]],
                         "shape": list(d["shape"])} for d in r["dets"]]
                masks = np.stack([d["mask_bits"] for d in r["dets"]]) if r["dets"] else np.zeros((0, 1), np.uint8)
                np.savez_compressed(p, meta=json.dumps(meta), masks=masks, latency_s=r["latency_s"])
                n += 1
                if n % 50 == 0:
                    print(f"segmented {n} frames, {time.time() - t0:.0f} s, latency p50 {np.median(lat):.2f} s", flush=True)
    print(json.dumps({"segmented": n, "wall_s": round(time.time() - t0, 1), "latency_p50_s": float(np.median(lat)) if lat else None}))


def load_dets(p, min_score, concepts=None):
    z = np.load(p, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    out = []
    for k, d in enumerate(meta):
        if d["score"] < min_score or (concepts is not None and d["concept"] not in concepts):
            continue
        h, w = d["shape"]
        m = np.unpackbits(z["masks"][k])[: h * w].reshape(h, w).astype(bool)
        out.append(Detection2D(d["concept"], d["score"], tuple(d["box_xyxy"]), m, None, None, "sam3-image(server)"))
    return out


def _R(q):
    w, x, y, z = q      # Isaac quaternion order (w, x, y, z)
    n = np.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def gt_objects(step, plan):
    """SCORING ONLY: simulator reference points (cup mid-height, lid centre) from steps.jsonl."""
    out = []
    for g in plan["gt"]:
        src = step.get(g["key"]) if g["key"] != "lid" else (step.get("lid") or {}).get("pose")
        if not src or not src.get("pos"):
            continue
        p = np.asarray(src["pos"], float) + _R(src.get("quat", [1, 0, 0, 0])) @ np.array([0, 0, g["ref_height_m"]])
        out.append({"gid": g["gid"], "concept": g["concept"], "pos": p.tolist()})
    return out


def gt_state(p, frames):
    sts = [visibility(f, p)["status"] for f in frames]
    if VISIBLE_CLEAR in sts:
        return "visible"
    if any(s not in (OUT_OF_VIEW, OUT_OF_RANGE) for s in sts):
        return "occluded"
    return "out_of_view"


def run_episode(ep, plan, condition, camset, cache):
    steps = {int(json.loads(l)["i"]): json.loads(l) for l in open(os.path.join(ep, "steps.jsonl")) if l.strip()}
    assoc = ObjectAssociator(condition_config(condition, plan["container_concepts"]))
    acc = _instrument(assoc)
    pipe = PerceptionPipeline(associator=assoc, cfg=PipelineConfig(save_artifacts=False, min_score=plan["min_score"]))
    records = []; seen = set(); last_vis = {}; nfr = 0; ndet = 0
    for frames in iter_episode_frames(ep, CAMSETS[camset], stride=plan["stride"]):
        if not frames:
            continue
        t = frames[0].stamp_s
        for f in frames:
            p = cache_path(cache, ep, f.source["idx"], f.sensor_id)
            dets = load_dets(p, plan["min_score"], plan["concepts"])
            ndet += len(dets); nfr += 1
            pipe.process(f, plan["concepts"], detections=dets)
        gt = []
        for g in gt_objects(steps[frames[0].source["idx"]], plan):
            st = gt_state(g["pos"], frames)
            disp = False
            if st == "visible":
                last_vis[g["gid"]] = g["pos"][:2]
            elif g["gid"] in last_vis:
                disp = float(np.linalg.norm(np.asarray(last_vis[g["gid"]]) - np.asarray(g["pos"][:2]))) > PRA_TOL_M
            gt.append({**g, "state": st, "displaced": disp})
        mem, res = snapshot(assoc, t, seen)
        records.append({"t": t, "gt": gt, "mem": mem, "resolve": res})
    ev = {}
    for e in assoc.events:
        ev[e["kind"]] = ev.get(e["kind"], 0) + 1
    return {"episode": os.path.relpath(ep, os.path.expanduser(plan["root"])), "condition": condition, "camset": camset,
            "frames": nfr, "detections": ndet, "steps": len(records), "assoc_ms_per_step": 1000 * acc["s"] / max(1, len(records)),
            "events": ev, "score": score_episode(records)}


def cmd_evaluate(a):
    plan = load_plan(a.episodes)
    os.makedirs(a.out, exist_ok=True)
    conds = a.conditions.split(",") if a.conditions else list(CONDITIONS)
    rows = []
    for ep in ep_dirs(plan, a.split):
        for camset in plan["camsets"]:
            for c in conds:
                t0 = time.time()
                r = run_episode(ep, plan, c, camset, a.cache)
                r["wall_s"] = round(time.time() - t0, 1)
                rows.append(r)
                s = r["score"]
                print(f"{r['episode']} {camset} {c}: idsw {s['idsw']} pra "
                      f"{np.mean([x['correct'] for x in s['pra_rows']]) if s['pra_rows'] else float('nan'):.3f} "
                      f"final {s['final_memory_success']} ({r['wall_s']} s)", flush=True)
    with open(os.path.join(a.out, f"episodes_{a.split}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summ = {}
    for camset in plan["camsets"]:
        for c in conds:
            summ[f"{camset}|{c}"] = aggregate([r["score"] for r in rows if r["camset"] == camset and r["condition"] == c])
            summ[f"{camset}|{c}"]["assoc_ms_per_step_mean"] = float(np.mean([r["assoc_ms_per_step"] for r in rows
                                                                            if r["camset"] == camset and r["condition"] == c]))
    tests = {}
    from crossbot.experiments.e3_object_memory import bootstrap_diff, episode_pra
    nonvis = ("occluded", "out_of_view", "contained")
    for camset in plan["camsets"]:
        def sel(c):
            return sorted([r for r in rows if r["camset"] == camset and r["condition"] == c], key=lambda r: r["episode"])
        if {"stateless", "persistent"} <= set(conds):
            A, B = sel("stateless"), sel("persistent")
            tests[f"{camset} R1 PRA non-visible: persistent - stateless"] = bootstrap_diff(
                [r["score"] for r in A], [r["score"] for r in B], key=lambda s: episode_pra(s, nonvis))
            tests[f"{camset} R2 IDSW per episode: stateless - persistent"] = bootstrap_diff(
                [r["score"] for r in B], [r["score"] for r in A], key=lambda s: float(s["idsw"]))
        if {"persistent", "persistent+motion"} <= set(conds):
            A, B = sel("persistent"), sel("persistent+motion")
            tests[f"{camset} RD2 IDSW per episode: (persistent+motion) - persistent"] = bootstrap_diff(
                [r["score"] for r in A], [r["score"] for r in B], key=lambda s: float(s["idsw"]))
    plan_sha = hashlib.sha256(open(a.episodes, "rb").read()).hexdigest()
    json.dump({"schema": "crossbot-e3/recorded-v1", "split": a.split, "plan": a.episodes, "plan_sha256": plan_sha,
               "evidence_class": "recorded sim data (Isaac Sim, SAM 3 image model, privileged GT for scoring only)",
               "summary": summ, "tests": tests}, open(os.path.join(a.out, f"summary_{a.split}.json"), "w"), indent=1)
    print(json.dumps({k: {"pra": v["pra"], "idsw": v["idsw_total"], "pos_med": v["pos_err_xy_m"]["median"]} for k, v in summ.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("segment", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--episodes", required=True); p.add_argument("--split", required=True); p.add_argument("--cache", required=True)
        if name == "segment":
            p.add_argument("--port", type=int, default=18741); p.add_argument("--key-file", default="~/.config/crossbot/sam3_server.key")
        else:
            p.add_argument("--out", required=True); p.add_argument("--conditions", default="")
    a = ap.parse_args()
    {"segment": cmd_segment, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
