#!/usr/bin/env python
"""EVALUATION ONLY: compare perception outputs (runs/perception/<run>) with simulator-side references. Nothing here
feeds back into perception. References used:
  hal xArm episode : the authored block (sim_node.py BLOCK0 = (0, 0, 0.926), 0.05 m cube, dynamic) and table top
                     (setup.json table.top_height); the block may have been pushed, so its error is an upper bound.
  pilot G1 head    : the recorded rendered depth (<idx>_truth.png) re-measured with the SAME SAM 3 mask -> isolates
                     the effect of the D435i observation model + pose handling on the centroid.
  pilot scene cams : the coffee-lab semantic layout at the recording's git commit, projected into the image: a
                     detection "hits" when its box contains the projected reference point (2D check; no depth there).
Also reports per-video-track identity consistency (distinct global entities per local track)."""
import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
import numpy as np  # noqa: E402

from crossbot.perception.geometry import measure_object, project  # noqa: E402
from crossbot.perception.types import CameraIntrinsics, DepthModel  # noqa: E402


def load(run):
    recs = [json.loads(l) for l in open(os.path.join(run, "memory_ingest.jsonl"))]
    return json.load(open(os.path.join(run, "summary.json"))), recs


def identity(recs, alias=None):
    """Per local track: distinct GLOBAL entities after following merges (alias: merged id -> surviving id)."""
    alias = alias or {}
    tr = defaultdict(list)
    for r in recs:
        if r["kind"] == "observation" and r.get("track_namespace") is not None:
            tr[(r["track_namespace"], r["local_track_id"])].append(r)
    rows = []
    for (ns, lid), rs in sorted(tr.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        ents = [alias.get(r["entity_id"], r["entity_id"]) for r in rs if r["entity_id"]]
        rows.append({"track": f"{ns}#{lid}", "frames": len(rs), "measured": sum(r["measured"] for r in rs),
                     "distinct_entities": len(set(ents)), "entities": sorted(set(ents)),
                     "unresolved": sum(r["decision"] == "unresolved" for r in rs),
                     "decisions": {d: sum(r["decision"] == d for r in rs) for d in {r["decision"] for r in rs}}})
    multi = [r for r in rows if r["distinct_entities"] > 1]
    return {"tracks": len(rows), "tracks_with_one_entity": sum(r["distinct_entities"] == 1 for r in rows),
            "tracks_split_across_entities": len(multi), "rows": rows}


def obs_by_concept(recs):
    out = defaultdict(list)
    for r in recs:
        if r["kind"] == "observation":
            out[r["concept"]].append(r)
    return out


def eval_hal(run, recs):
    setup = json.load(open(os.path.join(REPO, "setup.json")))
    top = setup["table"]["top_height"]
    block = np.array([0.0, 0.0, 0.926]); half = 0.025
    res = {}
    cube = [r for r in recs if r["kind"] == "observation" and "cube" in r["concept"] and r["measured"]]
    if cube:
        C = np.array([r["centroid_m"] for r in cube])
        xy = np.linalg.norm(C[:, :2] - block[:2], axis=1)
        # nearest point on the block surface (visible-surface centroid should lie on/near the surface)
        d_surface = np.linalg.norm(C - np.clip(C, block - half, block + half), axis=1)
        per = defaultdict(list)
        for r, e in zip(cube, xy):
            per[r["sensor_id"]].append(e)
        res["red_cube"] = {"n_measured": len(cube), "xy_err_m_median": float(np.median(xy)), "xy_err_m_p90": float(np.percentile(xy, 90)),
                           "z_m_median": float(np.median(C[:, 2])), "block_top_z": float(block[2] + half),
                           "dist_to_block_surface_m_median": float(np.median(d_surface)),
                           "per_sensor_xy_err_median": {k: float(np.median(v)) for k, v in per.items()},
                           "per_sensor_n": {k: len(v) for k, v in per.items()},
                           "sigma_m_median": float(np.median([np.sqrt(max(np.diag(np.array(r["covariance_m2"])))) for r in cube])),
                           "measurement_sigma_m_median": float(np.median([max(r["measurement_sigma_m"]) for r in cube])),
                           "reference": "authored initial pose (block is dynamic)"}
    tab = [r for r in recs if r["kind"] == "observation" and r["concept"] == "table" and r["measured"]]
    if tab:
        z = np.array([r["centroid_m"][2] for r in tab])
        res["table"] = {"n_measured": len(tab), "z_err_m_median": float(np.median(np.abs(z - top))), "top_height": top}
    return res


def eval_truth_depth(run, recs, src_dir, cam="g1_head_d435i"):
    """Re-measure each depth-camera observation with the rendered depth and the same mask."""
    meta = json.load(open(os.path.join(src_dir, "meta.json")))
    Kd = meta["cameras"][cam]["K"]["color"]
    rows = defaultdict(list)
    import cv2
    for r in recs:
        if r["kind"] != "observation" or not r["measured"] or r["sensor_id"] != cam:
            continue
        idx = r["provenance"]["frame_source"]["idx"]
        tp = os.path.join(src_dir, "frames", cam, f"{idx:06d}_truth.png")
        mp = r["refs"].get("mask")
        if not (os.path.exists(tp) and mp and os.path.exists(mp)):
            continue
        # truth.png is the clean rendered depth in the DEPTH imager frame (d435i_rig.py); register it to colour with
        # the same alignment the rig uses for the observation, so only the stereo observation model differs
        sys.path.insert(0, REPO)
        from alignment import align_depth_mm
        Kdd = meta["cameras"][cam]["K"]["depth"]
        tz = cv2.imread(tp, cv2.IMREAD_UNCHANGED)
        kd = np.array([Kdd[k] for k in ("fx", "fy", "cx", "cy")], np.float32)
        kc = np.array([Kd[k] for k in ("fx", "fy", "cx", "cy")], np.float32)
        z = align_depth_mm(tz, tz.shape[1], tz.shape[0], kd, kc, 0.015).astype(np.float32) / 1000.0
        m = cv2.imread(mp, cv2.IMREAD_UNCHANGED) > 0
        K = CameraIntrinsics.from_dict(Kd, z.shape[1], z.shape[0])
        T = None
        for l in open(os.path.join(src_dir, "frames", "index.jsonl")):
            q = json.loads(l)
            if q["cam"] == cam and q["idx"] == idx:
                T = np.array(q["T_world_optical"]); break
        g = measure_object(z, K, m, T, DepthModel())
        if not g["measured"]:
            continue
        e = float(np.linalg.norm(np.array(r["centroid_m"]) - g["centroid"]))
        s = float(np.sqrt(max(np.diag(np.array(r["covariance_m2"])))))
        sm = float(max(r["measurement_sigma_m"]))
        rows[r["concept"]].append((e, s, sm, r["depth_median_m"]))
    return {c: {"n": len(v), "centroid_err_vs_rendered_depth_m_median": float(np.median([x[0] for x in v])),
                "p90": float(np.percentile([x[0] for x in v], 90)), "reported_sigma_m_median": float(np.median([x[1] for x in v])),
                "measurement_sigma_m_median": float(np.median([x[2] for x in v])),
                "within_3_measurement_sigma": float(np.mean([x[0] <= 3 * x[2] for x in v])),
                "range_m_median": float(np.median([x[3] for x in v]))} for c, v in rows.items()}


def _layout(src_dir):
    meta = json.load(open(os.path.join(src_dir, "meta.json")))
    head = meta.get("git_head")
    try:
        return json.loads(subprocess.check_output(["git", "-C", REPO, "show", f"{head}:envs/coffee_lab/maps/coffee_lab_semantic.json"], text=True)), f"git {head[:7]}"
    except Exception:
        return json.load(open(os.path.join(REPO, "envs/coffee_lab/maps/coffee_lab_semantic.json"))), "HEAD (recording commit unavailable)"


def eval_layout_3d(summ, src_dir):
    """Final entities vs the authored layout (eval only): horizontal distance to the nearest layout item of the same
    kind (people: pos; chairs: seat pos; tables: distance to the table rectangle, 0 inside). Layout poses are where the
    scene was authored, not measured truth for dynamic people."""
    lay, src = _layout(src_dir)
    kinds = {"person": [(p["id"], p["pos"][:2], None) for p in lay.get("people", [])],
             "chair": [(s["id"], s["pos"][:2], None) for s in lay.get("seats", []) if s.get("pos")],
             "table": [(t["id"], t["centre"][:2], t.get("size")) for t in lay.get("delivery_tables", [])]}
    rows = []
    for e in summ["entities"]:
        refs = kinds.get(e["concept"])
        if not refs:
            continue
        c = np.array(e["centroid_m"][:2])
        best = None
        for rid, p, size in refs:
            p = np.array(p, float)
            if size:
                half = np.array(size[:2], float) / 2
                d = float(np.linalg.norm(np.maximum(np.abs(c - p) - half, 0)))
            else:
                d = float(np.linalg.norm(c - p))
            if best is None or d < best[1]:
                best = (rid, d)
        rows.append({"entity_id": e["entity_id"], "concept": e["concept"], "centroid_m": e["centroid_m"], "sigma_m": e.get("sigma_m"),
                     "n_obs": e["n_obs"], "status": e["status"], "nearest_layout": best[0], "xy_dist_m": round(best[1], 3)})
    return {"layout_source": src, "entities": rows}


def eval_scene_projection(run, recs, src_dir):
    meta = json.load(open(os.path.join(src_dir, "meta.json")))
    head = meta.get("git_head")
    try:
        lay = json.loads(subprocess.check_output(["git", "-C", REPO, "show", f"{head}:envs/coffee_lab/maps/coffee_lab_semantic.json"], text=True))
        lay_src = f"git {head[:7]}"
    except Exception:
        lay = json.load(open(os.path.join(REPO, "envs/coffee_lab/maps/coffee_lab_semantic.json"))); lay_src = "HEAD (recording commit unavailable)"
    refs = {"person": [(p["id"], [p["pos"][0], p["pos"][1], 0.75 if p.get("pose") == "sit" else 1.0]) for p in lay.get("people", [])],
            "door": [(d["id"], [d["centre"][0], d["centre"][1], 1.0]) for d in lay.get("doors", [])],
            "coffee cup": [(c["id"], list(c["pos"][:2]) + [c["pos"][2] + 0.05]) for c in lay.get("cups", [])],
            "serving tray": [("tray", list(lay["tray_pickup"]["tray_pos"][:2]) + [lay["tray_pickup"]["tray_pos"][2] + 0.01])] if lay.get("tray_pickup") else []}
    index = {}
    for l in open(os.path.join(src_dir, "frames", "index.jsonl")):
        q = json.loads(l); index[(q["cam"], q["idx"])] = np.array(q["T_world_optical"])
    by_frame = defaultdict(list)
    for r in recs:
        if r["kind"] == "observation" and r["sensor_id"].startswith("scene_"):
            by_frame[(r["sensor_id"], r["provenance"]["frame_source"]["idx"])].append(r)
    frames = sorted({(c, i) for (c, i) in index if c.startswith("scene_") and os.path.exists(os.path.join(src_dir, "frames", c, f"{i:06d}_rgb.png"))})
    out = {}
    for concept, objs in refs.items():
        for oid, p in objs:
            for cam in sorted({c for c, _ in frames}):
                n_in = hit = 0
                for (c, i) in frames:
                    if c != cam:
                        continue
                    K = CameraIntrinsics.from_dict(meta["cameras"][cam]["K"], 640, 360)
                    u, v, z = project(index[(c, i)], K, p)
                    if not (np.isfinite(u) and 0 <= u < 640 and 0 <= v < 360):
                        continue
                    n_in += 1
                    if any(r["concept"] == concept and r["box_xyxy"][0] - 8 <= u <= r["box_xyxy"][2] + 8 and r["box_xyxy"][1] - 8 <= v <= r["box_xyxy"][3] + 8
                           for r in by_frame.get((c, i), [])):
                        hit += 1
                if n_in:
                    out[f"{concept}:{oid}:{cam}"] = {"frames_in_view": n_in, "hit": hit, "rate": round(hit / n_in, 3),
                                                     "projected_uv_last": [round(u, 1), round(v, 1)], "note": "projection in image, occlusion not checked"}
    return {"layout_source": lay_src, "objects": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--kind", choices=["hal", "g1head", "depthcam", "scene"], required=True)
    ap.add_argument("--cam", default="g1_head_d435i")
    ap.add_argument("--src", default="")
    a = ap.parse_args()
    summ, recs = load(a.run)
    alias = {m: e["entity_id"] for e in summ["entities"] for m in e.get("merged_from", [])}
    res = {"run": a.run, "identity": identity(recs, alias), "entities_final": [
        {k: e[k] for k in ("entity_id", "concept", "centroid_m", "sigma_m", "n_obs", "status", "observers", "merged_from") if k in e}
        for e in summ["entities"]]}
    byc = obs_by_concept(recs)
    res["detections"] = {c: {"observations": len(v), "measured": sum(r["measured"] for r in v),
                             "no_depth_or_insufficient": sum(not r["measured"] for r in v),
                             "frames": len({(r["sensor_id"], r["stamp_s"]) for r in v}),
                             "entities": len({alias.get(r["entity_id"], r["entity_id"]) for r in v if r["entity_id"]}),
                             "decisions": {d: sum(r["decision"] == d for r in v) for d in {r["decision"] for r in v}},
                             "quality": {q: sum(q in r["quality"] for r in v) for q in {q for r in v for q in r["quality"]}}}
                         for c, v in byc.items()}
    res["missed_concepts"] = [c for c in summ["concepts"] if c not in byc]
    if a.kind == "hal":
        res["reference"] = eval_hal(a.run, recs)
    elif a.kind in ("g1head", "depthcam"):
        res["vs_rendered_depth"] = eval_truth_depth(a.run, recs, os.path.expanduser(a.src), a.cam)
        res["layout_3d"] = eval_layout_3d(summ, os.path.expanduser(a.src))
    else:
        res["projection_check"] = eval_scene_projection(a.run, recs, os.path.expanduser(a.src))
    res["latency"] = {"video": summ["video_tracking"], "image": summ["image_latency"], "gpu_peak_gb": summ["gpu_peak_gb"],
                      "geometry_s_per_frame": summ["pipeline_geometry_s_per_frame"]}
    res["events"] = {k: sum(e["kind"] == k for e in summ["events"]) for k in {e["kind"] for e in summ["events"]}}
    with open(os.path.join(a.run, "eval.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k not in ("identity",)}, indent=1, default=float)[:6000])
    print("IDENTITY", {k: v for k, v in res["identity"].items() if k != "rows"})


if __name__ == "__main__":
    main()
