"""Evaluate crossbot/perception/manip.py on a recorded Isaac episode (crossbot-episode/v1, datagen) with REAL SAM 3 masks
and the recorded colour-aligned D435i depth. Simulator ground truth (meta.json scene, steps.jsonl object_pose) is read
HERE ONLY, for scoring; it never reaches the estimator.

Usage (Spark, crossbot venv; SAM 3 server already running; key in $SAM3_SERVER_KEY):
  python tools/perception/eval_manip.py --episode <dir> --out runs/perception/manip_eval/<name> [--port 18741]
"""
from __future__ import annotations

import argparse, importlib.util, json, math, os, sys, time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from crossbot.perception.types import CameraIntrinsics, RGBDFrame          # noqa: E402
from crossbot.perception import manip as M                                  # noqa: E402

CONCEPTS = {"cup": "cup", "tray": "tray", "octagon marker": "handover", "square mat": "mat", "button": "button", "spout": "spout"}
KIND = {"cup": "cylinder_handle", "tray": "planar_box", "octagon marker": "planar_disc", "square mat": "planar_box",
        "button": "surface_point", "spout": "surface_point"}
GATE = {"cup": 0.06, "tray": 0.15, "handover": 0.06, "mat": 0.12, "button": 0.03, "spout": 0.06}


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def truth(meta, step):
    """Eval-only ground truth per object family: list of (point, yaw or None, extra)."""
    sc = meta["scene"]; fx = sc["fixtures"]; mach = sc["machine"]["features"]
    tgt = next(o for o in sc["objects"] if o["role"] == "target")
    op = step["object_pose"]; R = quat_R(op["quat"]); h = tgt["dims"].get("h", tgt["dims"].get("z", 0.08))
    g = {"cup": [(np.asarray(op["pos"]) + R @ [0, 0, h], None, {"axis_xy": np.asarray(op["pos"])[:2]})]}
    t = fx["tray"]; g["tray"] = [(np.asarray(t["pos"]) + [0, 0, t["size"][2]], math.radians(t["yaw_deg"]), {"size": t["size"][:2]})]
    m = fx["mat"]; g["mat"] = [(np.asarray(m["pos"]) + [0, 0, m["size"][2]], math.radians(m["yaw_deg"]), {"size": m["size"][:2]})]
    hs = fx["handover_spot"]; g["handover"] = [(np.asarray(hs["pos"]), None, {"radius": hs["radius"]})]
    g["button"] = [(np.asarray(p), None, {"name": n}) for n, p in mach["buttons"].items()]
    g["spout"] = [(np.asarray(mach["spout"]), None, {})]
    return g


def visible(T_wo, K, depth, X, tol=0.03):
    p = np.linalg.inv(T_wo) @ np.r_[X, 1.0]
    if p[2] <= 0.05:
        return False, None
    u, v = K.fx * p[0] / p[2] + K.cx, K.fy * p[1] / p[2] + K.cy
    if not (4 <= u < K.width - 4 and 4 <= v < K.height - 4):
        return False, float(p[2])
    d = depth[int(v), int(u)]
    return bool(d > 0 and d >= p[2] - tol), float(p[2])


def ang(a, b, period):
    d = (a - b) % period
    return min(d, period - d)


def load_client(port):
    path = Path(os.path.expanduser("~/Dhruv/wt/g1-tray/crossbot/perception/sam3_client.py"))
    spec = importlib.util.spec_from_file_location("crossbot.perception.sam3_client", path); mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Sam3Client(port=port, timeout_s=120)


def overlay(path, rgb, dets, poses, K, T_wo, gts, names=None, fam=None):
    from PIL import Image, ImageDraw
    im = Image.fromarray(rgb).convert("RGB"); a = np.asarray(im).copy()
    cols = {"cup": (40, 200, 90), "tray": (230, 160, 40), "handover": (60, 140, 255), "mat": (200, 60, 200), "button": (255, 60, 60), "spout": (0, 220, 220)}
    for d in dets:
        c = np.array(cols[fam if fam else CONCEPTS[d.concept]]); a[d.mask] = (0.55 * a[d.mask] + 0.45 * c).astype(np.uint8)
    im = Image.fromarray(a); dr = ImageDraw.Draw(im)
    Ti = np.linalg.inv(T_wo)
    def uv(X):
        p = Ti @ np.r_[X, 1.0]
        return (K.fx * p[0] / p[2] + K.cx, K.fy * p[1] / p[2] + K.cy) if p[2] > 0.05 else None
    for fam, lst in gts.items():
        for X, _, _ in lst:
            q = uv(X)
            if q:
                dr.line([q[0] - 7, q[1] - 7, q[0] + 7, q[1] + 7], fill=(255, 255, 255), width=2)
                dr.line([q[0] - 7, q[1] + 7, q[0] + 7, q[1] - 7], fill=(255, 255, 255), width=2)
    for o in poses:
        T = o.T_np; q0 = uv(T[:3, 3])
        if not q0:
            continue
        for k, col in ((0, (255, 40, 40)), (1, (40, 255, 40)), (2, (60, 120, 255))):
            if k < 2 and not o.orientation_measured[2] and o.estimator != "planar_box":
                continue
            q1 = uv(T[:3, 3] + 0.04 * T[:3, k])
            if q1:
                dr.line([q0, q1], fill=col, width=3)
        dr.ellipse([q0[0] - 4, q0[1] - 4, q0[0] + 4, q0[1] + 4], outline=(0, 0, 0), width=2)
        dr.text((q0[0] + 6, q0[1] - 14), f"{fam or CONCEPTS[o.concept]} {1000 * np.linalg.norm(o.sigma_pos_m):.0f}mm 1s", fill=(0, 0, 0))
    im.save(path, quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=18741)
    ap.add_argument("--cams", default="right_wrist:1,left_wrist:2,bird_eye:2", help="cam:stride")
    ap.add_argument("--overlay-frames", default="20,45,70,95")
    ap.add_argument("--max-images", type=int, default=260)
    ap.add_argument("--prompts", default="", help="validation: override prompt list, '|'-separated")
    ap.add_argument("--only", default="", help="validation: comma list of families to evaluate")
    ap.add_argument("--validation", action="store_true", help="datagen perception_validation capture: per-row target/camera, per-stage diagnosis")
    a = ap.parse_args()
    if a.validation:
        return run_validation(a)
    ep = Path(a.episode); out = Path(a.out); (out / "overlays").mkdir(parents=True, exist_ok=True)
    meta = json.load(open(ep / "meta.json")); steps = [json.loads(l) for l in open(ep / "steps.jsonl")]
    calib = meta.get("calibration_id", "unknown")
    client = load_client(a.port)
    recs, n_img = [], 0
    ovf = {int(x) for x in a.overlay_frames.split(",") if x}
    tracks = {}
    try:
        for i in range(1, len(steps)):
            fpath = ep / "frames" / f"{i:06d}.npz"
            if not fpath.exists() or fpath.stat().st_size < 1000 or not steps[i].get("T_world_cam"):
                continue
            npz = np.load(fpath); st = steps[i]; gts = truth(meta, st)
            for cs in a.cams.split(","):
                cam, stride = cs.split(":")
                if i % int(stride) or n_img >= a.max_images:
                    continue
                Kc = meta["cameras"][cam]["K_color"]; W, H = meta["cameras"][cam]["size"]
                K = CameraIntrinsics(Kc["fx"], Kc["fy"], Kc["cx"], Kc["cy"], W, H)
                T_wo = np.asarray(st["T_world_cam"][cam], float)
                depth = npz[cam + "_aligned_mm"].astype(np.float32) / 1000.0
                f = RGBDFrame("xarm_bimanual", cam, float(st["t_sim"]), "sim", npz[cam + "_rgb"], depth, K, T_wo, float(st["t_sim"]),
                              map_frame="world", optical_frame=cam + "_color_optical_frame", pose_sigma_m=0.002,
                              source={"calibration_id": calib, "episode": meta["episode"], "index": i})
                t0 = time.time(); dets = client.segment(f.rgb, list(CONCEPTS)); t_seg = time.time() - t0; n_img += 1
                poses, t_est = [], 0.0
                for d in dets:
                    t1 = time.time()
                    try:
                        o = M.estimate_pose(f, d.mask, d.concept, KIND[d.concept], provenance={"score": round(float(d.score), 3), "segmenter": "sam3-image"})
                        poses.append(o)
                    except Exception as ex:
                        pass
                    t_est += time.time() - t1
                rec = {"i": i, "cam": cam, "t_sim": st["t_sim"], "phase": st.get("phase"), "seg_s": round(t_seg, 3), "est_s": round(t_est, 3),
                       "n_dets": len(dets), "objects": {}}
                for fam in set(CONCEPTS.values()):
                    lst = gts[fam]
                    vis = [visible(T_wo, K, depth, X) for X, _, _ in lst]
                    cand = [o for o in poses if CONCEPTS[o.concept] == fam]
                    best = None
                    for o in cand:
                        for j, (X, yaw, ex) in enumerate(lst):
                            ref = np.r_[ex["axis_xy"], X[2]] if fam == "cup" else X
                            e = o.position - ref
                            if np.linalg.norm(e) <= GATE[fam] and (best is None or np.linalg.norm(e) < best[0]):
                                best = (float(np.linalg.norm(e)), o, j, e)
                    r = {"visible": any(v for v, _ in vis), "range_m": min([z for _, z in vis if z] or [None]) if any(z for _, z in vis) else None,
                         "n_cand": len(cand), "matched": best is not None}
                    if best:
                        _, o, j, e = best; X, yaw, ex = lst[j]
                        r.update({"err_xy_mm": round(1000 * float(np.linalg.norm(e[:2])), 2), "err_z_mm": round(1000 * float(e[2]), 2),
                                  "sigma_mm": [round(1000 * s, 2) for s in o.sigma_pos_m], "nsig": [round(float(abs(e[k]) / max(o.sigma_pos_m[k], 1e-6)), 2) for k in range(3)],
                                  "orientation_measured": list(o.orientation_measured), "dims_m": [round(x, 4) for x in o.dims_m],
                                  "valid": not M.validate_pose_record(o.to_record()), "range_m": round(float(np.linalg.norm(o.position - T_wo[:3, 3])), 3)})
                        if yaw is not None and fam in ("tray", "mat"):
                            r["err_yaw_deg"] = round(math.degrees(ang(math.atan2(o.T_np[1, 0], o.T_np[0, 0]), yaw, math.pi)), 2)
                            r["err_size_mm"] = [round(1000 * (o.dims_m[k] - sorted(ex["size"], reverse=True)[k]), 1) for k in range(2)]
                        if fam == "cup":
                            r["err_rim_z_mm"] = round(1000 * float(o.position[2] - X[2]), 2)
                        if fam == "button":
                            r["button"] = ex["name"]
                    rec["objects"][fam] = r
                # tracking without segmentation on the right wrist: rate + accuracy
                if cam == "right_wrist":
                    cupd = [o for o in poses if o.concept == "cup"]
                    tr = tracks.get("cup")
                    if tr is not None:
                        t2 = time.time(); o2 = M.track_pose(f, tr); rec["track_s"] = round(time.time() - t2, 4)
                        if o2 is not None:
                            gx = np.asarray(gts["cup"][0][2]["axis_xy"])
                            rec["track_err_xy_mm"] = round(1000 * float(np.linalg.norm(o2.position[:2] - gx)), 2); tracks["cup"] = o2
                        else:
                            rec["track_lost"] = True; tracks["cup"] = cupd[0] if cupd else None
                    elif cupd:
                        tracks["cup"] = cupd[0]
                recs.append(rec)
                if i in ovf:
                    overlay(out / "overlays" / f"{cam}_{i:03d}.jpg", f.rgb, dets, poses, K, T_wo, gts)
                print(json.dumps({"i": i, "cam": cam, "seg_s": rec["seg_s"], "dets": len(dets),
                                  "matched": [k for k, v in rec["objects"].items() if v["matched"]]}), flush=True)
    finally:
        try:
            client.conn.close()
        except Exception:
            pass
    (out / "frames.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    summ = summarize(recs)
    summ.update({"episode": meta["episode"], "images": n_img, "concepts": CONCEPTS, "calibration_id": calib,
                 "note": "real SAM 3 masks + recorded D435i-model aligned depth; ground truth used for scoring only"})
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print("EVAL_DONE", json.dumps(summ)[:3000], flush=True)


def summarize(recs):
    S = {"latency": {}, "per_object": {}}
    seg = sorted(r["seg_s"] for r in recs)
    if seg:
        S["latency"]["sam3_per_image_s"] = {"p50": seg[len(seg) // 2], "p95": seg[int(0.95 * (len(seg) - 1))], "n": len(seg)}
    est = sorted(r["est_s"] for r in recs)
    if est:
        S["latency"]["pose_est_per_image_s"] = {"p50": est[len(est) // 2], "p95": est[int(0.95 * (len(est) - 1))]}
    tr = sorted(r["track_s"] for r in recs if "track_s" in r)
    if tr:
        S["latency"]["track_per_frame_s"] = {"p50": tr[len(tr) // 2], "p95": tr[int(0.95 * (len(tr) - 1))], "n": len(tr),
                                             "lost": sum(1 for r in recs if r.get("track_lost")),
                                             "err_xy_mm_p50": float(np.median([r["track_err_xy_mm"] for r in recs if "track_err_xy_mm" in r] or [np.nan]))}
    fams = sorted({k for r in recs for k in r["objects"]})
    for fam in fams:
        for cam in sorted({r["cam"] for r in recs}) + ["all"]:
            rows = [r["objects"][fam] for r in recs if fam in r["objects"] and (cam == "all" or r["cam"] == cam)]
            vis = [x for x in rows if x["visible"]]; m = [x for x in vis if x["matched"]]
            fp = sum(1 for x in rows if not x["visible"] and x["n_cand"] > 0)
            d = {"frames": len(rows), "visible": len(vis), "detected_matched": len(m), "detection_rate": round(len(m) / len(vis), 3) if vis else None,
                 "cand_when_not_visible": fp}
            if m:
                exy = np.array([x["err_xy_mm"] for x in m]); ez = np.array([x["err_z_mm"] for x in m])
                d.update({"err_xy_mm": {"p50": round(float(np.median(exy)), 1), "p90": round(float(np.percentile(exy, 90)), 1), "max": round(float(exy.max()), 1)},
                          "err_z_mm_median_abs": round(float(np.median(np.abs(ez))), 1),
                          "within_2sigma_xyz": [round(float(np.mean([x["nsig"][k] <= 2 for x in m])), 2) for k in range(3)],
                          "valid_contract": round(float(np.mean([x["valid"] for x in m])), 2)})
                yaw = [x["err_yaw_deg"] for x in m if "err_yaw_deg" in x]
                if yaw:
                    d["err_yaw_deg"] = {"p50": round(float(np.median(yaw)), 2), "p90": round(float(np.percentile(yaw, 90)), 2)}
                rz = [x["err_rim_z_mm"] for x in m if "err_rim_z_mm" in x]
                if rz:
                    d["err_rim_z_mm_median"] = round(float(np.median(rz)), 1)
                rng = [x["range_m"] for x in m]
                for lo, hi in ((0, 0.4), (0.4, 0.7), (0.7, 3)):
                    sel = [x["err_xy_mm"] for x in m if lo <= x["range_m"] < hi]
                    if sel:
                        d.setdefault("err_xy_mm_by_range", {})[f"{lo}-{hi}m"] = {"n": len(sel), "p50": round(float(np.median(sel)), 1)}
            S["per_object"].setdefault(fam, {})[cam] = d
    return S



# ===================================================================================== validation-capture mode (v3)
VPROMPTS = {"cup": ["cup", "mug"], "button": ["button", "control panel button"], "spout": ["spout", "coffee outlet"],
            "handover": ["round marker", "disc", "coaster"], "tray": ["tray", "wooden tray"]}
VKIND = {"cup": "cylinder_handle", "button": "surface_point", "spout": "surface_point", "handover": "planar_disc", "tray": "planar_box"}
VGATE = {"cup": 0.03, "button": 0.012, "spout": 0.03, "handover": 0.03, "tray": 0.06}


def vtruth(meta, step, fam):
    """Eval-only labels. cup: axis xy at rim height; button: all 6 cap points (nearest scored); tray: top centre."""
    f = meta["machine_pose"]["features"]; sc = meta["scene"]
    if fam == "cup":
        tgt = next(o for o in sc["objects"] if o["role"] == "target"); op = step.get("object_pose") or {"pos": tgt["pos"], "quat": [1, 0, 0, 0]}
        R = quat_R(op["quat"]); h = tgt["dims"]["h"]; p = np.asarray(op["pos"], float)
        return [(p + R @ [0, 0, h], None, {"name": "rim"})]
    if fam == "button":
        n = np.asarray(f["button_normal"], float)
        return [(np.asarray(p, float), None, {"name": k, "normal": n}) for k, p in f["buttons"].items()]
    if fam == "spout":
        return [(np.asarray(f["spout"], float), None, {"name": "spout"})]
    if fam == "handover":
        return [(np.asarray(sc["fixtures"]["handover_spot"]["pos"], float), None, {"name": "handover"})]
    t = sc["fixtures"]["tray"]
    return [(np.asarray(t["pos"], float) + [0, 0, t["size"][2]], math.radians(t["yaw_deg"]), {"name": "tray", "size": t["size"][:2]})]


def run_validation(a):
    ep = Path(a.episode); out = Path(a.out); (out / "overlays").mkdir(parents=True, exist_ok=True)
    meta = json.load(open(ep / "meta.json")); steps = [json.loads(l) for l in open(ep / "steps.jsonl")]
    calib = meta.get("calibration_id", "unknown"); client = load_client(a.port)
    fam_of = {"cup": "cup", "panel": "button", "button": "button", "button panel": "button", "spout": "spout",
              "handover": "handover", "handover marker": "handover", "handover_spot": "handover", "button_panel": "button", "tray": "tray"}
    recs = []; seen_vp = set()
    try:
        for i, st in enumerate(steps):
            pv = st.get("perception_validation") or {}
            fpath = ep / "frames" / f"{st.get('i', i):06d}.npz"
            if not pv or not fpath.exists() or fpath.stat().st_size < 1000:
                continue
            fam = fam_of.get(pv["concept"], pv["concept"]); cam = pv["camera"]
            if fam not in VPROMPTS or (a.only and fam not in a.only.split(",")):
                continue
            npz = np.load(fpath)
            Kc = meta["cameras"][cam]["K_color"]; W, H = meta["cameras"][cam]["size"]
            K = CameraIntrinsics(Kc["fx"], Kc["fy"], Kc["cx"], Kc["cy"], W, H)
            T_wo = np.asarray(st["T_world_cam"][cam], float)
            depth = npz[cam + "_aligned_mm"].astype(np.float32) / 1000.0
            f = RGBDFrame("xarm_bimanual", cam, float(st["t_sim"]), "sim", npz[cam + "_rgb"], depth, K, T_wo, float(st["t_sim"]),
                          map_frame="world", optical_frame=cam + "_color_optical_frame", pose_sigma_m=0.002,
                          source={"calibration_id": calib, "episode": meta["episode"], "index": i})
            prompts = (a.prompts.split("|") if a.prompts else VPROMPTS[fam])
            t0 = time.time(); dets = client.segment(f.rgb, prompts); t_seg = time.time() - t0
            gts = vtruth(meta, st, fam)
            gpx = pv.get("pixel_privileged_eval_only")
            vp = (pv["concept"], cam, pv.get("requested_distance_m"))
            rec = {"i": i, "fam": fam, "cam": cam, "viewpoint": list(vp), "range_req_m": pv.get("requested_distance_m"),
                   "range_m": pv.get("actual_distance_m"), "seg_s": round(t_seg, 3), "n_dets": len(dets),
                   "per_prompt": {p: sum(1 for d in dets if d.concept == p) for p in prompts}}
            stage, best, poses, t_est = "no_mask", None, [], 0.0
            hit_masks = []
            if dets:
                stage = "mask_wrong"
                for d in dets:
                    if gpx is not None:
                        u, v = int(round(gpx[0])), int(round(gpx[1]))
                        if fam in ("button", "spout"):     # small targets: any of the labelled points inside the mask
                            ok = any(_mask_hits(d.mask, _px(T_wo, K, X), 8) for X, _, _ in gts)
                        else:
                            ok = _mask_hits(d.mask, (u, v), 8)
                    else:
                        ok = False
                    if ok:
                        hit_masks.append(d)
                if hit_masks:
                    stage = "geometry_rejected"
                for d in hit_masks:
                    t1 = time.time()
                    try:
                        o = M.estimate_pose(f, d.mask, d.concept, VKIND[fam], provenance={"score": round(float(d.score), 3)})
                    except Exception as ex:
                        rec.setdefault("geometry_errors", []).append(f"{type(ex).__name__}: {ex}"[:160]); t_est += time.time() - t1
                        continue
                    t_est += time.time() - t1; poses.append(o)
                    for j, (X, yaw, ex) in enumerate(gts):
                        e = o.position - (np.r_[X[:2], o.position[2]] if fam == "cup" and False else X)
                        dist = float(np.linalg.norm(e))
                        if best is None or dist < best[0]:
                            best = (dist, o, j, e, d.concept)
                if poses:
                    stage = "pose_error" if best is None or best[0] > VGATE[fam] else "ok"
            rec.update({"stage": stage, "est_s": round(t_est, 3)})
            if best is not None:
                dist, o, j, e, pr = best; X, yaw, ex = gts[j]
                rec.update({"prompt": pr, "err_mm": round(1000 * dist, 2), "err_xyz_mm": [round(1000 * float(x), 2) for x in e],
                            "sigma_mm": [round(1000 * s, 2) for s in o.sigma_pos_m],
                            "nsig": [round(float(abs(e[k]) / max(o.sigma_pos_m[k], 1e-6)), 2) for k in range(3)],
                            "target": ex["name"], "orientation_measured": list(o.orientation_measured),
                            "dims_m": [round(x, 4) for x in o.dims_m], "quality": list(o.quality), "n_points": o.n_points,
                            "valid_contract": not M.validate_pose_record(o.to_record())})
                if o.surface_normal is not None and "normal" in ex:
                    rec["normal_err_deg"] = round(math.degrees(math.acos(max(-1, min(1, abs(float(np.dot(o.surface_normal, ex["normal"]))))))), 2)
                if yaw is not None:
                    rec["yaw_err_deg"] = round(math.degrees(ang(math.atan2(o.T_np[1, 0], o.T_np[0, 0]), yaw, math.pi)), 2)
                    rec["size_err_mm"] = [round(1000 * (o.dims_m[k] - sorted(ex["size"], reverse=True)[k]), 1) for k in range(2)]
            recs.append(rec)
            if vp not in seen_vp:
                seen_vp.add(vp)
                overlay(out / "overlays" / f"{fam}_{cam}_{int(100 * (pv.get('requested_distance_m') or 0)):02d}cm_{i:03d}.jpg",
                        f.rgb, [d for d in dets], poses, K, T_wo, {fam: gts}, names=VPROMPTS[fam], fam=fam)
            print(json.dumps({k: rec.get(k) for k in ("i", "fam", "cam", "range_req_m", "stage", "err_mm", "seg_s", "per_prompt")}), flush=True)
    finally:
        try:
            client.conn.close()
        except Exception:
            pass
    (out / "frames.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    S = vsummary(recs)
    S.update({"episode": meta["episode"], "calibration_id": calib, "prompts": VPROMPTS, "gates_m": VGATE,
              "note": "real SAM 3 + recorded aligned depth on the datagen perception_validation_v3 capture; labels eval-only"})
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    print("EVAL_DONE", json.dumps(S)[:4000], flush=True)


def _px(T_wo, K, X):
    p = np.linalg.inv(T_wo) @ np.r_[X, 1.0]
    return (int(round(K.fx * p[0] / p[2] + K.cx)), int(round(K.fy * p[1] / p[2] + K.cy))) if p[2] > 0.05 else None


def _mask_hits(mask, uv, r):
    if uv is None:
        return False
    u, v = uv; H, W = mask.shape
    if not (0 <= u < W and 0 <= v < H):
        return False
    return bool(mask[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1].any())


def vsummary(recs):
    S = {"latency": {}, "per_target": {}}
    seg = sorted(r["seg_s"] for r in recs)
    if seg:
        S["latency"]["sam3_per_image_s"] = {"p50": seg[len(seg) // 2], "p95": seg[int(0.95 * (len(seg) - 1))], "n": len(seg)}
    for fam in sorted({r["fam"] for r in recs}):
        for rr in sorted({r["range_req_m"] for r in recs if r["fam"] == fam}) + ["all"]:
            rows = [r for r in recs if r["fam"] == fam and (rr == "all" or r["range_req_m"] == rr)]
            st = {}
            for r in rows:
                st[r["stage"]] = st.get(r["stage"], 0) + 1
            d = {"n": len(rows), "cam": sorted({r["cam"] for r in rows}), "stages": st}
            ok = [r for r in rows if "err_mm" in r]
            if ok:
                e = np.array([r["err_mm"] for r in ok])
                d.update({"err_mm_best_p50": round(float(np.median(e)), 1), "err_mm_best_max": round(float(e.max()), 1),
                          "within_2sigma_xyz": [round(float(np.mean([r["nsig"][k] <= 2 for r in ok])), 2) for k in range(3)]})
                ne = [r["normal_err_deg"] for r in ok if "normal_err_deg" in r]
                if ne:
                    d["normal_err_deg_p50"] = round(float(np.median(ne)), 1)
                ye = [r["yaw_err_deg"] for r in ok if "yaw_err_deg" in r]
                if ye:
                    d["yaw_err_deg_p50"] = round(float(np.median(ye)), 2)
            S["per_target"].setdefault(fam, {})[str(rr)] = d
    return S


if __name__ == "__main__":
    main()
