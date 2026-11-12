"""Outlet detector candidate selection (TRAINING viewpoints) and validation (pre-registered HELD-OUT viewpoints).

Inputs to every candidate are deployable only (crossbot/perception/outlet.py). Evaluation labels (the station spout
feature, privileged sim truth) are used only for scoring and for the depth-consistency visibility truth borrowed
from eval_validation_v3.py. Phase A (2026-11-12 06:10) frames are spent held-out evidence: this tool refuses to
run selection on an episode whose capture_plan is not the pre-registered one.

  python tools/perception/eval_outlet_candidates.py segment  --episode E --cache C          # SAM 3 :18741, serial
  python tools/perception/eval_outlet_candidates.py evaluate --episode E --cache C --prereg P --out O

Selection rule, readiness bar, gate grid and viewpoint split are read from the pre-registration file P and its sha256
is recorded; nothing is chosen on held-out data.
"""
from __future__ import annotations
import argparse, dataclasses, hashlib, json, math, os, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "perception"))
import eval_validation_v3 as ev                                               # noqa: E402
from crossbot.perception import manip as M, outlet as O                       # noqa: E402
from crossbot.perception.target_gate import GATE_SPECS, gate_target, TARGET_READINESS   # noqa: E402
from crossbot.perception.types import FrameRejected                           # noqa: E402
import outlet_visibility as OV                                                # noqa: E402

TOL = 0.010          # within-10 mm acceptance criterion (readiness bar)


def _objarr(items):
    a = np.empty(len(items), dtype=object)
    for k, v in enumerate(items):
        a[k] = v
    return a


def _save(path, dets, shape, extra=None):
    np.savez_compressed(path, concept=np.array([d["concept"] for d in dets], dtype=object),
                        score=np.array([d["score"] for d in dets], float),
                        mask_bits=_objarr([np.asarray(d["mask_bits"], np.uint8) for d in dets]),
                        shape=np.array(shape), extra=json.dumps(extra or {}))


def _load(path):
    z = np.load(path, allow_pickle=True); H, W = [int(x) for x in z["shape"]]
    out = [{"concept": str(c), "score": float(s), "mask": np.unpackbits(np.asarray(mb, np.uint8).ravel())[: H * W].reshape(H, W).astype(bool)}
           for c, s, mb in zip(z["concept"], z["score"], z["mask_bits"])]
    return out, json.loads(str(z["extra"]))


def usable(a, st):
    """Frame filter from --sets and --integrity (void viewpoints are never segmented or scored)."""
    pv = st.get("perception_validation") or {}
    if pv.get("set") not in a.sets.split(","):
        return False
    if a.integrity:
        vp = json.load(open(a.integrity))["viewpoints"].get(pv.get("viewpoint_id"))
        if vp is None or not vp["valid"]:
            return False
    return True


def cmd_segment(a):
    ep, cache = Path(a.episode), Path(a.cache); cache.mkdir(parents=True, exist_ok=True)
    meta, steps = ev.load_episode(ep)
    key = (os.environ.get("SAM3_SERVER_KEY") or open(os.path.expanduser("~/.config/crossbot/sam3_server.key")).read().strip()).encode()
    conn, n = None, 0
    for i in range(len(steps)):
        if not usable(a, steps[i]):
            continue
        z = np.load(ep / "frames" / f"{i:06d}.npz")
        for cam in ev.CAMS:
            fw, fc = cache / f"{i:06d}_{cam}_whole.npz", cache / f"{i:06d}_{cam}_crop.npz"
            if fw.exists() and fc.exists() and (cache / f"{i:06d}_{cam}_hcrop.npz").exists() and not a.force:
                continue
            if conn is None:
                conn = ev.Sam3Conn(a.port, key)
            rgb = z[cam + "_rgb"]
            r = conn.segment(rgb, list(O.WHOLE_IMAGE_PROMPTS)); dets = r["dets"]
            _save(fw, dets, [480, 848] if not dets else list(dets[0]["shape"]), {"latency_s": r["latency_s"]})
            whole, _ = _load(fw)
            rois = O.whole_image(whole, O.ROI_PROMPTS, "roi")
            if rois:
                box = O.roi_crop_box(rois[0]["mask"]); crop, s = O.crop_upscale(rgb, box)
                rc = conn.segment(crop, list(O.CROP_PROMPTS))
                _save(fc, rc["dets"], list(crop.shape[:2]), {"box": list(box), "scale": s, "latency_s": rc["latency_s"]})
            else:
                _save(fc, [], [1, 1], {"box": None})
            fh = cache / f"{i:06d}_{cam}_hcrop.npz"
            hb = O.handle_roi_box(whole)
            if hb is not None:
                hc, hs_ = O.crop_upscale(rgb, hb)
                rh = conn.segment(hc, list(O.HANDLE_CROP_PROMPTS))
                _save(fh, rh["dets"], list(hc.shape[:2]), {"box": list(hb), "scale": hs_, "latency_s": rh["latency_s"]})
            else:
                _save(fh, [], [1, 1], {"box": None})
            n += 1
            if n % 9 == 0:
                conn.close(); conn = None; time.sleep(0.5); print(f"  {n} images", flush=True)
    if conn:
        conn.close()
    print("SEGMENT_DONE", flush=True)


def frame_candidates(cache, i, cam, frame, names=O.CANDIDATES):
    whole, _ = _load(cache / f"{i:06d}_{cam}_whole.npz")
    crop, ex = _load(cache / f"{i:06d}_{cam}_crop.npz")
    hf = cache / f"{i:06d}_{cam}_hcrop.npz"
    hcrop, hex_ = _load(hf) if hf.exists() else ([], {"box": None})

    def crop_dets(box):
        if ex.get("box") is None or tuple(ex["box"]) != tuple(box):
            return []
        return [dict(d, mask=O.uncrop_mask(d["mask"], box, ex["scale"], frame.depth_m.shape)) for d in crop]

    def handle_crop_dets(box):
        if hex_.get("box") is None or tuple(hex_["box"]) != tuple(box):
            return []
        return [dict(d, mask=O.uncrop_mask(d["mask"], box, hex_["scale"], frame.depth_m.shape)) for d in hcrop]
    return {c: O.candidate_masks(c, frame, whole, crop_dets, handle_crop_dets) for c in names}


def deploy(frame, cands, spec, limit=4):
    """First candidate (score order) that yields a surface_point pose AND passes the gate. Label-free."""
    tried = []
    for d in cands[:limit]:
        try:
            o = M.estimate_pose(frame, d["mask"], "spout", "surface_point", provenance={"sam3_score": round(d["score"], 3)})
        except (FrameRejected, ValueError, np.linalg.LinAlgError) as e:
            tried.append({"concept": d["concept"], "err": type(e).__name__}); continue
        g = gate_target(frame, d["mask"], o, spec)
        if d.get("position_world") is not None:            # candidate-defined point (e.g. twin-tip midpoint), label-free
            T = o.T_np.copy(); T[:3, 3] = np.asarray(d["position_world"], float)
            C6 = np.asarray(o.cov6, float).copy()
            if d.get("pair_masks") is not None:            # midpoint covariance from the two tip estimates: (Ca + Cb) / 4
                try:
                    oa = M.estimate_pose(frame, d["pair_masks"][0], "spout", "surface_point")
                    ob = M.estimate_pose(frame, d["pair_masks"][1], "spout", "surface_point")
                    C6[:3, :3] = (np.asarray(oa.cov6, float)[:3, :3] + np.asarray(ob.cov6, float)[:3, :3]) / 4.0
                except (FrameRejected, ValueError, np.linalg.LinAlgError):
                    pass
            o = dataclasses.replace(o, T=tuple(tuple(float(v) for v in row) for row in T),
                                    cov6=tuple(tuple(float(v) for v in row) for row in C6))
        tried.append({"concept": d["concept"], "accepted": g.accepted, "reasons": list(g.reasons)})
        if g.accepted:
            return o, tried
    return None, tried


def select_on_train(table, order):
    """Pre-registered rule: among configs with >= 1 visible TRAIN frame, zero accepted TRAIN negatives and zero
    wrong-location accepts, pick the highest TRAIN within-10 mm rate (> 0); ties -> earliest in `order`
    (simpler candidate, frozen gate first). None if nothing qualifies. Held-out data are never read here."""
    ok = [k for k in order if table[k]["train"]["n_visible"] and table[k]["train"]["negatives_accepted"] == 0
          and table[k]["train"]["wrong_location"] == 0 and (table[k]["train"]["rate"] or 0) > 0]
    return max(ok, key=lambda k: (table[k]["train"]["rate"], -order.index(k))) if ok else None


def independent_groups(poses, pos_m, ang_deg):
    """Greedy clustering of MEASURED camera poses {viewpoint_id: 4x4}: two viewpoints are the same group if their
    positions are within pos_m AND optical axes within ang_deg. Returns a list of sorted id lists."""
    ids = sorted(poses); groups = []
    for v in ids:
        T = np.asarray(poses[v], float)
        for g in groups:
            R = np.asarray(poses[g[0]], float)
            ang = np.degrees(np.arccos(np.clip(T[:3, 2] @ R[:3, 2], -1, 1)))
            if np.linalg.norm(T[:3, 3] - R[:3, 3]) <= pos_m and ang <= ang_deg:
                g.append(v); break
        else:
            groups.append([v])
    return groups


def heldout_groups(train_poses, held_poses, pos_m, ang_deg):
    """Independent held-out groups, excluding any held-out viewpoint that falls within the threshold of a TRAIN pose
    (disjointness enforced on measured poses, not only on planned ids)."""
    leak = sorted({h for h, T in held_poses.items() for t_ in train_poses.values()
                   if len(independent_groups({"_h": T, "_t": t_}, pos_m, ang_deg)) == 1})
    return independent_groups({k: v for k, v in held_poses.items() if k not in leak}, pos_m, ang_deg), leak


def verdict(selected, held, n_groups, bar):
    """Pre-registered decision. Order: no selection -> false accepts -> coverage -> rate."""
    if selected is None:
        return "not_ready_no_candidate_selected_on_train"
    if held is None:
        return "inconclusive_no_heldout_data"
    if held["negatives_accepted"] or held["wrong_location"]:
        return "not_ready_false_accepts_on_heldout"
    if n_groups < bar["min_independent_visible_groups"]:
        return "inconclusive_insufficient_viewpoint_coverage"
    if not held["n_visible"] or held["rate"] is None or held["rate"] < bar["min_visible_accept_rate"]:
        return "not_ready_rate_below_bar"
    return "meets_bar_evidence_only_readiness_flag_stays_off"


def calibrate(train_rows, held_rows, spec):
    """Pre-registered sigma calibration: alpha fitted on TRAIN viewpoint groups only (eval_validation_v3.fit_alpha),
    leave-one-group-out within train, then held-out coverage at that alpha. Reported separately from readiness."""
    out = {"n_train_frames": len(train_rows), "n_heldout_frames": len(held_rows),
           "n_train_groups": len({r["group"] for r in train_rows}), "n_heldout_groups": len({r["group"] for r in held_rows})}
    if not train_rows:
        out["status"] = "no_train_rows"; return out
    a = ev.fit_alpha(train_rows); out["alpha_train"] = round(a, 3)
    out["train_raw"] = ev.coverage(train_rows); out["train_logo"] = ev.calibration(train_rows).get("leave_one_viewpoint_out")
    out["heldout_at_alpha_train"] = ev.coverage(held_rows, a) if held_rows else None
    cov = (out["heldout_at_alpha_train"] or {}).get("joint")
    ok_groups = out["n_heldout_groups"] >= spec["min_heldout_groups"]
    out["status"] = ("insufficient_heldout_groups" if not ok_groups else
                     "calibrated" if cov is not None and cov >= spec["min_joint_coverage"] else "not_calibrated")
    return out


def cmd_evaluate(a):
    ep, cache, out = Path(a.episode), Path(a.cache), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pre = json.load(open(a.prereg)); pre_sha = hashlib.sha256(open(a.prereg, "rb").read()).hexdigest()
    meta, steps = ev.load_episode(ep)
    if meta.get("capture_plan") != pre["capture_plan_id"]:
        raise SystemExit(f"episode capture_plan {meta.get('capture_plan')!r} != pre-registered {pre['capture_plan_id']!r}")
    grid = {g["id"]: dataclasses.replace(GATE_SPECS["outlet"], **g["overrides"]) for g in pre["gate_grid"]}
    planned = {v["id"]: v["set"] for v in pre["viewpoints"]}
    vdef = pre.get("visibility", {}).get("definition", "point_v3")
    vpar = pre.get("visibility", {}).get("params", {"tol_m": OV.TOL_M, "min_vis": OV.MIN_VIS})
    vgeom = OV.load_geometry() if vdef == "tip_surface_v4" else None
    if vgeom is not None and pre["visibility"].get("geometry_sha256") and \
            hashlib.sha256(open(OV.GEOMETRY, "rb").read()).hexdigest() != pre["visibility"]["geometry_sha256"]:
        raise SystemExit("tip geometry differs from the pre-registered sha256")
    vp_json = ep.parent / (ep.name + "_viewpoints.json")
    capture_summary = json.load(open(vp_json)).get("summary") if vp_json.exists() else None
    rows, cam_pose = [], {}
    for i, st in enumerate(steps):
        pv = st.get("perception_validation") or {}
        vset = pv.get("set")
        if vset not in ("train", "heldout") or not usable(a, st):
            continue
        if planned.get(pv.get("viewpoint_id")) != vset:
            raise SystemExit(f"frame {i}: viewpoint {pv.get('viewpoint_id')!r} set {vset!r} not in the pre-registration")
        cam_pose.setdefault(pv["viewpoint_id"], np.asarray(st["T_world_cam"]["left_wrist"], float))
        z = np.load(ep / "frames" / f"{i:06d}.npz"); lab = ev.labels(meta, st)["spout"][0]
        tips = OV.tip_samples_world(lab["point"], meta["machine_pose"]["facing"], vgeom) if vdef == "tip_surface_v4" else None
        for cam in ev.CAMS:
            fr = ev.make_frame(meta, st, z, cam, i)
            vis = (OV.visibility_tip_surface(fr, lab["point"], tips, tol=vpar["tol_m"], min_vis=vpar["min_vis"])
                   if vdef == "tip_surface_v4" else ev.visibility(fr, lab))
            cands = frame_candidates(cache, i, cam, fr)
            for c in O.CANDIDATES:
                for gid, spec in grid.items():
                    o, tried = deploy(fr, cands[c], spec)
                    err = float(np.linalg.norm(o.position - lab["point"])) if o is not None else None
                    ev_ = (o.position - lab["point"]) if o is not None else None
                    C3 = np.asarray(o.cov6, float)[:3, :3] if o is not None else None
                    st_ = vis["state"]
                    kind = ("ambiguous" if st_ in ev.AMBIG else
                            ("negative_fp" if o is not None else "negative_tn") if st_ in ev.NEG else
                            ("tp" if o is not None and err <= TOL else "wrong_location" if o is not None else "fn"))
                    rows.append({"i": i, "cam": cam, "set": vset, "viewpoint_id": pv.get("viewpoint_id"), "candidate": c,
                                 "gate": gid, "vis": st_, "kind": kind, "err_mm": None if err is None else round(1000 * err, 2),
                                 "n_cands": len(cands[c]), "tried": tried,
                                 "err_vec_m": None if ev_ is None else [round(float(x), 5) for x in ev_],
                                 "cov3": None if C3 is None else C3.round(9).tolist(),
                                 "range_m": vis.get("range_m") or vis.get("range")})
    with open(out / "records.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    def agg(sel):
        vis = [r for r in sel if r["kind"] in ("tp", "fn", "wrong_location")]
        neg = [r for r in sel if r["kind"].startswith("negative")]
        tp = sum(r["kind"] == "tp" for r in vis); wl = sum(r["kind"] == "wrong_location" for r in vis)
        fp = sum(r["kind"] == "negative_fp" for r in neg)
        vps = sorted({r["viewpoint_id"] for r in vis})
        return {"n_visible": len(vis), "tp_within_10mm": tp, "rate": round(tp / len(vis), 3) if vis else None,
                "wrong_location": wl, "n_negative": len(neg), "negatives_accepted": fp,
                "n_ambiguous": sum(r["kind"] == "ambiguous" for r in sel), "visible_viewpoints": len(vps),
                "err_mm_tp": [r["err_mm"] for r in vis if r["kind"] == "tp"]}
    table = {}
    for c in O.CANDIDATES:
        for gid in grid:
            table[f"{c}|{gid}"] = {s_: agg([r for r in rows if r["candidate"] == c and r["gate"] == gid and r["set"] == s_]) for s_ in ("train", "heldout")}
    # ---- selection on TRAIN only (rule from the pre-registration); held-out rows are not passed in
    order = [f"{c}|{g['id']}" for c in O.CANDIDATES for g in pre["gate_grid"]]
    frozen = pre.get("frozen_config")
    selected = frozen if frozen else select_on_train({k: {"train": v["train"]} for k, v in table.items()}, order)
    bar = pre["readiness_bar"]
    held = table[selected]["heldout"] if selected else None
    gp = pre["independence"]
    vis_ids = {s_: sorted({r["viewpoint_id"] for r in rows if r["set"] == s_ and r["cam"] == "left_wrist"
                           and r["vis"] == "visible"}) for s_ in ("train", "heldout")}
    groups, leak = heldout_groups({v: cam_pose[v] for v in vis_ids["train"]}, {v: cam_pose[v] for v in vis_ids["heldout"]},
                                  gp["pos_m"], gp["axis_deg"])
    decision = verdict(selected, held, len(groups), bar)
    calib = None
    if selected and pre.get("calibration"):
        c_, g_ = selected.split("|")
        def crow(r):
            e = np.asarray(r["err_vec_m"], float); C = np.asarray(r["cov3"], float) + np.eye(3) * 1e-12
            return {"group": r["viewpoint_id"], "nsig": [float(abs(e[k]) / math.sqrt(C[k, k])) for k in range(3)],
                    "maha2": float(e @ np.linalg.solve(C, e)), "rbin": ev.range_bin(r.get("range_m") or 0.3)}
        acc = {s_: [crow(r) for r in rows if r["candidate"] == c_ and r["gate"] == g_ and r["set"] == s_ and r["kind"] in ("tp", "wrong_location")
                    and r["cam"] == "left_wrist"] for s_ in ("train", "heldout")}
        calib = calibrate(acc["train"], acc["heldout"], pre["calibration"])
    meets = decision.startswith("meets_bar")
    res = {"schema": "crossbot-perception/outlet-candidates-v1", "prereg_sha256": pre_sha, "prereg": a.prereg,
           "selection_rule": pre.get("selection_rule") or {"frozen_config": pre.get("frozen_config"), "rationale": pre.get("frozen_config_rationale")}, "selected_on_train": selected, "readiness_bar": bar,
           "heldout_of_selected": held, "verdict": decision, "meets_bar_on_heldout": meets,
           "heldout_independent_visible_groups": groups, "heldout_excluded_too_close_to_train": leak,
           "capture_summary": capture_summary, "visibility_definition": vdef, "calibration": calib,
           "readiness_flag_in_code": TARGET_READINESS.get("outlet"), "table": table,
           "sets_scored": a.sets, "integrity": a.integrity,
           "provenance": {"repo_head": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
                          "repo_code_dirty": bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "crossbot", "tools", "tests"], capture_output=True, text=True).stdout.strip()),
                          "episode": str(ep), "cache": str(cache), "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("selected_on_train", "heldout_of_selected", "verdict")}, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("segment"); s.add_argument("--episode", required=True); s.add_argument("--cache", required=True)
    s.add_argument("--port", type=int, default=18741); s.add_argument("--force", action="store_true"); s.set_defaults(f=cmd_segment)
    for p_ in (s,):
        p_.add_argument("--sets", default="train,heldout"); p_.add_argument("--integrity", default=None)
    e = sp.add_parser("evaluate"); e.add_argument("--episode", required=True); e.add_argument("--cache", required=True)
    e.add_argument("--prereg", required=True); e.add_argument("--out", required=True); e.set_defaults(f=cmd_evaluate)
    e.add_argument("--sets", default="train,heldout"); e.add_argument("--integrity", default=None)
    a = ap.parse_args(); a.f(a)


if __name__ == "__main__":
    main()
