#!/usr/bin/env python3
"""Independent read-only QA of multitable press recordings (crossbot-episode/v1). Never modifies sources.
Writes per-episode JSONL with accept_candidate / exclude and reasons. Recorder labels are inputs to compare, not truth."""
import ast, glob, hashlib, json, os, sys, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
REPO = Path(os.environ.get("REPO", str(Path.home() / "Dhruv/wt/dataset-lerobot")))
sys.path.insert(0, str(REPO))
from crossbot.datasets.lerobot_export import load_episode, first_frame_discontinuity   # noqa
from crossbot.datasets import skills as SK                                             # noqa
from crossbot.hal.episode import validate_episode                                      # noqa

ROOT = Path.home() / "Dhruv/data/multitable"
RUNS = ["run_v3", "run_v4", "run_v5_right", "run_v6_left"]
CAMS = ("left_wrist", "right_wrist", "bird_eye")
HZ = 15.0


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def lit(v):
    if isinstance(v, str):
        try:
            return ast.literal_eval(v)
        except Exception:
            return None
    return v


def npz_header_check(p):
    """Keys/shapes/dtypes from npy headers without decompressing arrays."""
    out = {}
    with zipfile.ZipFile(p) as z:
        for n in z.namelist():
            with z.open(n) as f:
                ver = np.lib.format.read_magic(f)
                shape, fortran, dtype = np.lib.format._read_array_header(f, ver)
            out[n[:-4]] = (tuple(shape), str(dtype))
    return out


def batch_info():
    info = {}
    for r in RUNS:
        for b in sorted(glob.glob(str(ROOT / r / "batch_*"))):
            s = Path(b) / "summary.json"; ab = Path(b) / "ABORTED.txt"
            d = json.load(open(s)) if s.exists() else None
            info[b] = {"aborted": ab.exists(), "has_summary": d is not None,
                       "kit_error_count": (d or {}).get("stats", {}).get("kit_error_count"),
                       "tracking_failures": (d or {}).get("stats", {}).get("tracking_failures"),
                       "stop_reason": (d or {}).get("stats", {}).get("stop_reason"),
                       "episodes": {e.get("dir"): e for e in (d or {}).get("episodes", [])}}
    return info


def qa_episode(d, binfo):
    d = Path(d); r = {"dir": str(d), "run": d.parts[-3], "batch": d.parts[-2], "episode": d.name, "reasons": [], "notes": []}
    meta = json.load(open(d / "meta.json")); man = json.load(open(d / "manifest.json")) if (d / "manifest.json").exists() else None
    mt = lit(meta.get("multitable")) or {}; scene = lit(meta.get("scene")) or {}
    r.update(task=meta.get("task"), button=meta.get("variant"), layout=mt.get("layout_id"), table=meta.get("table_id"),
             side=meta.get("machine_side"), seed=meta.get("scene_seed"), split_group_recorder=meta.get("split_group"),
             machine_pose_local=mt.get("machine_pose_local"), code=meta.get("code"), setup_sha256_lf=meta.get("setup_sha256_lf"),
             physx_mode=(mt.get("physx") or {}).get("mode"), excluded_by_recorder=meta.get("excluded_from_training"),
             target_source=meta.get("target_source"), collision_world_source=meta.get("collision_world_source"),
             scene_json_sha=hashlib.sha256(json.dumps(scene, sort_keys=True, default=str).encode()).hexdigest()[:16])
    r["cell_partitions"] = bool(mt.get("cell_partitions"))
    if not r["cell_partitions"]:
        r["reasons"].append("no cell partitions: neighbouring stations visible in wrist views (visually confirmed run_v3/batch_000 t1)")
    r["provenance_format"] = "scene/machine_pose/multitable stored as Python repr strings" if isinstance(meta.get("scene"), str) else "json"
    bi = binfo.get(str(d.parent), {})
    r["batch_aborted"] = bi.get("aborted"); r["batch_kit_errors"] = bi.get("kit_error_count"); r["batch_tracking_failures"] = bi.get("tracking_failures")
    if bi.get("aborted"):
        r["reasons"].append("batch ABORTED (not data)")
    if not bi.get("has_summary"):
        r["reasons"].append("batch has no summary.json")
    rec = bi.get("episodes", {}).get(str(d)) or (json.loads(man.get("notes")) if man and man.get("notes") else {})
    r["recorder_ok"] = rec.get("ok"); r["recorder_check"] = rec.get("check"); r["recorder_frames"] = rec.get("frames")
    hits = [h.get("hit") and str(h.get("collider", "")).endswith(f"btn_{meta.get('variant')}/cap") for h in (rec.get("press_diag") or {}).get("line_hits", [])]
    r["line_hits_on_target_cap"] = f"{sum(hits)}/{len(hits)}"
    r["recorder_neighbour_max_mm"] = max((rec.get("neighbour_max_travel_mm") or {}).values() or [None]) if rec.get("neighbour_max_travel_mm") else None
    # integrity
    if man is None:
        r["reasons"].append("manifest missing"); return r
    bad = [k for k, i in man["files"].items() if not (d / k).exists() or (d / k).stat().st_size != i["bytes"] or sha(d / k) != i["sha256"]]
    r["hash_ok"] = not bad; r["manifest_sha256"] = sha(d / "manifest.json")
    if bad:
        r["reasons"].append(f"hash mismatch {len(bad)} files")
    rows = [json.loads(l) for l in open(d / "steps.jsonl") if l.strip()]
    fr = sorted((d / "frames").glob("*.npz"))
    r["steps"] = len(rows); r["frames"] = len(fr); r["manifest_frames"] = man.get("frames")
    if not (len(rows) == len(fr) == man.get("frames")):
        r["reasons"].append(f"count mismatch steps {len(rows)} frames {len(fr)} manifest {man.get('frames')}")
    if r["recorder_frames"] is not None and r["recorder_frames"] != len(rows):
        r["notes"].append(f"recorder summary frames {r['recorder_frames']} != stored {len(rows)} (summary counts differently; stored manifest consistent)")
    # frame headers (every frame) + decoded sample
    hdr_bad = 0; exp = {f"{c}_{k}" for c in CAMS for k in ("rgb", "depth_mm", "aligned_mm")}
    for p in fr:
        try:
            h = npz_header_check(p)
            ok = exp <= set(h) and all(h[f"{c}_rgb"] == ((480, 848, 3), "uint8") and h[f"{c}_depth_mm"][1] == "uint16" for c in CAMS)
        except Exception:
            ok = False
        hdr_bad += (not ok)
    r["frame_header_bad"] = hdr_bad
    if hdr_bad:
        r["reasons"].append(f"{hdr_bad} frames missing/corrupt camera arrays")
    rgb_blank = []; low_depth = []
    for p in [fr[i] for i in np.linspace(0, len(fr) - 1, min(8, len(fr))).astype(int)] if fr else []:
        with np.load(p) as z:
            for c in CAMS:
                a = z[f"{c}_rgb"]; dd = z[f"{c}_aligned_mm"]; raw = z[f"{c}_depth_mm"]
                if a.std() < 1.0:
                    rgb_blank.append(f"{p.stem}:{c}:std{a.std():.2f}")
                vf = float((raw > 0).mean())
                if vf < 0.05:
                    low_depth.append(f"{p.stem}:{c}:valid{vf:.3f}")
    r["sampled_rgb_blank"] = rgb_blank; r["sampled_low_valid_depth"] = low_depth
    # full pass: every frame, every camera (blank RGB, frozen RGB runs while the arm moves, bird-eye depth validity)
    prev = {c: None for c in CAMS}; frozen = {c: 0 for c in CAMS}; maxfrozen = {c: 0 for c in CAMS}; blank_all = {c: 0 for c in CAMS}
    be_valid = []
    for p in fr:
        with np.load(p) as z:
            for c in CAMS:
                a = z[f"{c}_rgb"][::8, ::8]
                if a.std() < 1.0:
                    blank_all[c] += 1
                if prev[c] is not None and np.array_equal(a, prev[c]):
                    frozen[c] += 1; maxfrozen[c] = max(maxfrozen[c], frozen[c])
                else:
                    frozen[c] = 0
                prev[c] = a
            be_valid.append(float((z["bird_eye_depth_mm"][::8, ::8] > 0).mean()))
    r["full_rgb_blank_frames"] = blank_all; r["max_identical_consecutive_rgb"] = maxfrozen
    r["bird_eye_depth_valid_min"] = round(min(be_valid), 3) if be_valid else None
    if any(blank_all.values()):
        r["reasons"].append(f"blank RGB frames {blank_all}")
    acting = (scene.get("goal") or {}).get("arm") if isinstance(scene, dict) else None
    if acting and maxfrozen.get(f"{acting}_wrist", 0) >= 5:
        r["reasons"].append(f"acting wrist RGB frozen for {maxfrozen[f'{acting}_wrist']} consecutive frames")
    if be_valid and min(be_valid) < 0.3:
        r["reasons"].append(f"bird_eye depth valid fraction drops to {min(be_valid):.2f}")
    if rgb_blank:
        r["reasons"].append(f"{len(rgb_blank)} sampled RGB images blank")
    if any(":bird_eye:" in x for x in low_depth):
        r["reasons"].append("bird_eye depth nearly empty in sampled frames")
    if low_depth:
        r["notes"].append(f"{len(low_depth)} sampled wrist depth images <5% valid (camera within D435i min range during press, physically expected)")
    # timing
    t = np.array([x.get("t_sim") for x in rows], float); dt = np.diff(t)
    r["dt_min_max"] = [round(float(dt.min()), 6), round(float(dt.max()), 6)] if len(dt) else None
    reg = len(dt) and np.allclose(dt, 1 / HZ, atol=1e-6)
    sens = all(all(abs(float(x["t_sensor"][c]) - x["t_sim"]) < 1e-9 for c in CAMS) for x in rows)
    idx = [x["i"] for x in rows]; r["index_contiguous"] = idx == list(range(idx[0], idx[0] + len(idx))) if idx else False
    r["sim_clock_regular_15hz"] = bool(reg); r["sensor_eq_sim_time"] = bool(sens)
    if not reg: r["reasons"].append("irregular sim clock")
    if not sens: r["reasons"].append("sensor timestamps differ from sim time")
    if not r["index_contiguous"]: r["reasons"].append("step index gaps")
    # actions/state
    ep = load_episode(d)
    v = validate_episode(str(d), check_hashes=False)
    errs = (v or {}).get("errors") if isinstance(v, dict) else (v if isinstance(v, list) else [])
    r["validate_errors"] = errs[:5] if errs else []
    if errs:
        r["reasons"].append("validate_episode errors")
    finite = all(np.all(np.isfinite(x["action"][a]["q"])) and np.isfinite(x["action"][a]["gripper"]) for x in rows for a in ("left", "right"))
    r["actions_complete_finite"] = bool(finite)
    if not finite: r["reasons"].append("missing/non-finite actions")
    ep["meta"] = dict(ep["meta"]); ep["meta"]["scene"] = scene
    ver = SK.verify_press(ep); r["verifier"] = ver
    st = first_frame_discontinuity(ep); r["stale_start"] = bool(st); r["stale_detail"] = st
    sys.path.insert(0, str(REPO / "tools" / "datasets"))
    from export_skills import stale_trim
    r["trim_start"] = stale_trim(ep) if st else 0
    if r["trim_start"]:
        ver2 = SK.verify_press(ep, r["trim_start"]); r["verifier_after_trim_ok"] = ver2.get("ok")
        if not ver2.get("ok"):
            r["reasons"].append("verifier fails after stale-frame trim")
    if not ver.get("ok"):
        r["reasons"].append("independent press verifier FAILED: " + json.dumps({k: ver.get("checks", {}).get(k) for k in ("target_max_travel_mm", "target_final_travel_mm", "other_max_travel_mm", "machine_ok", "precondition_ok", "idle_arm_max_joint_motion_rad", "object_max_disp_mm")}))
    if bool(ver.get("ok")) != bool(rec.get("ok")):
        r["reasons"].append(f"verifier/recorder disagree (recorder {rec.get('ok')})")
    if man.get("success") is not True:
        r["reasons"].append(f"recorded outcome {man.get('outcome')}: {man.get('failure_mode')}")
    if r["line_hits_on_target_cap"] != "5/5":
        r["reasons"].append(f"press line hits on target cap {r['line_hits_on_target_cap']}")
    if (r.get("code") or {}).get("dirty") is not False:
        r["reasons"].append("code commit dirty/unknown")
    if r["physx_mode"] != "cpu":
        r["notes"].append(f"physx mode {r['physx_mode']}")
    return r


def main():
    out = Path(sys.argv[1]); binfo = batch_info()
    dirs = sorted(p for r in RUNS for p in glob.glob(str(ROOT / r / "batch_*" / "t*__press_button__*")))
    res = []
    for d in dirs:
        try:
            res.append(qa_episode(d, binfo))
        except Exception as e:
            res.append({"dir": d, "reasons": [f"QA error {e!r}"[:300]], "notes": []})
    # dedupe by scene and by (layout, seed, button)
    by_scene = defaultdict(list); by_key = defaultdict(list)
    for r in res:
        by_scene[r.get("scene_json_sha")].append(r["dir"]); by_key[(r.get("layout"), r.get("seed"), r.get("button"))].append(r["dir"])
    for r in res:
        dup = [x for x in by_scene[r.get("scene_json_sha")] if x != r["dir"]] + [x for x in by_key[(r.get("layout"), r.get("seed"), r.get("button"))] if x != r["dir"]]
        r["duplicates"] = sorted(set(dup))
        valid = sorted(x for x in set(dup) | {r["dir"]} if not next(y for y in res if y["dir"] == x).get("batch_aborted"))
        if dup and valid and r["dir"] != valid[0] and not r.get("batch_aborted"):
            r["reasons"].append("duplicate scene of " + valid[0])
        if dup and r.get("batch_aborted"):
            r["notes"].append("scene re-recorded after abort in " + ", ".join(x for x in valid if x != r["dir"]))
    # grouped splits: hold out whole machine layouts (orientation geometry), one per side, deterministic salted hash
    layouts = sorted({r.get("layout") for r in res if r.get("layout")})
    held = set()
    for side in ("L", "R"):
        cand = [l for l in layouts if l.startswith(side)]
        if cand:
            held.add(min(cand, key=lambda l: hashlib.sha256(f"crossbot-press-mt-v1:{l}".encode()).hexdigest()))
    for r in res:
        r["split_group"] = f"layout:{r.get('layout')}"; r["split"] = "heldout" if r.get("layout") in held else "train"
        r["decision"] = "accept_candidate" if not r["reasons"] else "exclude"
        r["retained_labels"] = {"camera_baseline": "v0 (colour offset +15 mm optical x; reviewed sign mismatch, fix pending, never pool with corrected baseline)",
                                "physics_backend": f"isaac-6 {r.get('physx_mode')} PhysX on GB10 (not pooled with laptop GPU PhysX)",
                                "machine_asset": "D00154 real mesh with multitable asset fixes (stray physicsScene/nested articulation removed)",
                                "recorder_excluded_from_training": r.get("excluded_by_recorder"), "training_ready": False}
    with open(out, "w") as f:
        for r in res:
            f.write(json.dumps(r, default=str) + "\n")
    c = Counter(r["decision"] for r in res)
    print(json.dumps({"episodes": len(res), "decisions": c, "heldout_layouts": sorted(held),
                      "reasons": Counter(x.split(":")[0].split(" (")[0] for r in res for x in r["reasons"])}, default=str))


if __name__ == "__main__":
    main()
