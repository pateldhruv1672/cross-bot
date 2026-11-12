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
import argparse, dataclasses, hashlib, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "perception"))
import eval_validation_v3 as ev                                               # noqa: E402
from crossbot.perception import manip as M, outlet as O                       # noqa: E402
from crossbot.perception.target_gate import GATE_SPECS, gate_target, TARGET_READINESS   # noqa: E402
from crossbot.perception.types import FrameRejected                           # noqa: E402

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


def cmd_segment(a):
    ep, cache = Path(a.episode), Path(a.cache); cache.mkdir(parents=True, exist_ok=True)
    meta, steps = ev.load_episode(ep)
    key = (os.environ.get("SAM3_SERVER_KEY") or open(os.path.expanduser("~/.config/crossbot/sam3_server.key")).read().strip()).encode()
    conn, n = None, 0
    for i in range(len(steps)):
        z = np.load(ep / "frames" / f"{i:06d}.npz")
        for cam in ev.CAMS:
            fw, fc = cache / f"{i:06d}_{cam}_whole.npz", cache / f"{i:06d}_{cam}_crop.npz"
            if fw.exists() and fc.exists() and not a.force:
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
            n += 1
            if n % 9 == 0:
                conn.close(); conn = None; time.sleep(0.5); print(f"  {n} images", flush=True)
    if conn:
        conn.close()
    print("SEGMENT_DONE", flush=True)


def frame_candidates(cache, i, cam, frame):
    whole, _ = _load(cache / f"{i:06d}_{cam}_whole.npz")
    crop, ex = _load(cache / f"{i:06d}_{cam}_crop.npz")

    def crop_dets(box):
        if ex.get("box") is None or tuple(ex["box"]) != tuple(box):
            return []
        return [dict(d, mask=O.uncrop_mask(d["mask"], box, ex["scale"], frame.depth_m.shape)) for d in crop]
    return {c: O.candidate_masks(c, frame, whole, crop_dets) for c in O.CANDIDATES}


def deploy(frame, cands, spec, limit=4):
    """First candidate (score order) that yields a surface_point pose AND passes the gate. Label-free."""
    tried = []
    for d in cands[:limit]:
        try:
            o = M.estimate_pose(frame, d["mask"], "spout", "surface_point", provenance={"sam3_score": round(d["score"], 3)})
        except (FrameRejected, ValueError, np.linalg.LinAlgError) as e:
            tried.append({"concept": d["concept"], "err": type(e).__name__}); continue
        g = gate_target(frame, d["mask"], o, spec)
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


def meets_bar(held, bar):
    return bool(held and held["n_visible"] and held["rate"] is not None and held["rate"] >= bar["min_visible_accept_rate"]
                and held["negatives_accepted"] == 0 and held["wrong_location"] == 0
                and held["visible_viewpoints"] >= bar.get("min_visible_viewpoints", 0))


def cmd_evaluate(a):
    ep, cache, out = Path(a.episode), Path(a.cache), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pre = json.load(open(a.prereg)); pre_sha = hashlib.sha256(open(a.prereg, "rb").read()).hexdigest()
    meta, steps = ev.load_episode(ep)
    if meta.get("capture_plan") != pre["capture_plan_id"]:
        raise SystemExit(f"episode capture_plan {meta.get('capture_plan')!r} != pre-registered {pre['capture_plan_id']!r}")
    grid = {g["id"]: dataclasses.replace(GATE_SPECS["outlet"], **g["overrides"]) for g in pre["gate_grid"]}
    rows = []
    for i, st in enumerate(steps):
        pv = st.get("perception_validation") or {}
        vset = pv.get("set")
        if vset not in ("train", "heldout"):
            continue
        z = np.load(ep / "frames" / f"{i:06d}.npz"); lab = ev.labels(meta, st)["spout"][0]
        for cam in ev.CAMS:
            fr = ev.make_frame(meta, st, z, cam, i); vis = ev.visibility(fr, lab)
            cands = frame_candidates(cache, i, cam, fr)
            for c in O.CANDIDATES:
                for gid, spec in grid.items():
                    o, tried = deploy(fr, cands[c], spec)
                    err = float(np.linalg.norm(o.position - lab["point"])) if o is not None else None
                    st_ = vis["state"]
                    kind = ("ambiguous" if st_ in ev.AMBIG else
                            ("negative_fp" if o is not None else "negative_tn") if st_ in ev.NEG else
                            ("tp" if o is not None and err <= TOL else "wrong_location" if o is not None else "fn"))
                    rows.append({"i": i, "cam": cam, "set": vset, "viewpoint_id": pv.get("viewpoint_id"), "candidate": c,
                                 "gate": gid, "vis": st_, "kind": kind, "err_mm": None if err is None else round(1000 * err, 2),
                                 "n_cands": len(cands[c]), "tried": tried})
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
    # ---- selection on TRAIN only (rule from the pre-registration)
    order = [f"{c}|{g['id']}" for c in O.CANDIDATES for g in pre["gate_grid"]]
    selected = select_on_train(table, order)
    bar = pre["readiness_bar"]
    held = table[selected]["heldout"] if selected else None
    meets = meets_bar(held, bar)
    res = {"schema": "crossbot-perception/outlet-candidates-v1", "prereg_sha256": pre_sha, "prereg": a.prereg,
           "selection_rule": pre["selection_rule"], "selected_on_train": selected, "readiness_bar": bar,
           "heldout_of_selected": held, "meets_bar_on_heldout": meets,
           "readiness_flag_in_code": TARGET_READINESS.get("outlet"), "table": table,
           "provenance": {"repo_head": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
                          "repo_code_dirty": bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "crossbot", "tools", "tests"], capture_output=True, text=True).stdout.strip()),
                          "episode": str(ep), "cache": str(cache), "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("selected_on_train", "heldout_of_selected", "meets_bar_on_heldout")}, indent=1))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("segment"); s.add_argument("--episode", required=True); s.add_argument("--cache", required=True)
    s.add_argument("--port", type=int, default=18741); s.add_argument("--force", action="store_true"); s.set_defaults(f=cmd_segment)
    e = sp.add_parser("evaluate"); e.add_argument("--episode", required=True); e.add_argument("--cache", required=True)
    e.add_argument("--prereg", required=True); e.add_argument("--out", required=True); e.set_defaults(f=cmd_evaluate)
    a = ap.parse_args(); a.f(a)


if __name__ == "__main__":
    main()
