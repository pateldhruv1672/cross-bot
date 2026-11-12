"""Perception validation on the final coffee station (datagen perception_validation_v3 capture).

Real SAM 3 masks (server tools/perception/sam3_server.py, :18741, serial) + the recorded colour-aligned D435i depth,
K and capture-time optical transforms -> crossbot.perception.manip pose-v1 observations, on ALL THREE cameras of every
recorded frame, for the station concepts (cup, buttons, button panel, spout/outlet, handover marker, tray).

Separation of roles (do not blur):
  * Detector/estimator inputs: RGB, aligned depth, K, T_world_optical only. Detection is label-free: per family the
    highest-scoring SAM 3 mask that yields a geometric pose is the output ("deployable selection").
  * Evaluation-only labels (privileged sim truth from meta.json scene / steps.jsonl object_pose, target_source=privileged)
    are read here for SCORING and for a label-assisted per-stage DIAGNOSIS that is reported separately and never feeds
    the selection. Layout targets are never substituted for perceived ones.
  * Visibility truth is a depth-consistency test of labelled surface sample points against the recorded aligned depth
    (eval-only proxy). The portafilter-occluded spout outlet is therefore a labelled NEGATIVE: the correct output is
    "no accepted spout target"; any accepted spout pose there is a false positive.
  * Covariance calibration uses held-out VIEWPOINT groups (camera-pose clusters), never adjacent burst frames: each
    viewpoint group is one fold, burst frames inside a group share the fold, coverage is averaged per group.

Stages (run on the Spark, crossbot venv):
  python tools/perception/eval_validation_v3.py segment  --episode <capture dir> --cache <dir>       # needs SAM 3
  python tools/perception/eval_validation_v3.py evaluate --episode <capture dir> --cache <dir>[,<dir>] --out <dir> \
         [--prompts family=p1|p2]
  python tools/perception/eval_validation_v3.py prompt-study --episode <dir> --cache <dirs> --family handover \
         --candidates "a|b|c" --out <json>      # vocabulary chosen on training viewpoints, scored on held-out ones
"""
from __future__ import annotations

import argparse, hashlib, json, math, os, sys, time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from crossbot.perception.types import CameraIntrinsics, RGBDFrame, FrameRejected   # noqa: E402
from crossbot.perception import manip as M                                          # noqa: E402

CAMS = ("left_wrist", "right_wrist", "bird_eye")
# Fixed before scoring from the scene vocabulary (no prompt search on labels). family -> prompts, estimator, TP gate.
FAMILIES = {
    "cup":      {"prompts": ["cup", "mug"], "kind": "cylinder_handle", "gate_m": 0.030, "score": "xyz"},
    "button":   {"prompts": ["button", "coffee machine button"], "kind": "surface_point", "gate_m": 0.012, "score": "xyz"},
    "panel":    {"prompts": ["button panel", "control panel"], "kind": "surface_point", "gate_m": 0.030, "score": "xyz"},
    "spout":    {"prompts": ["coffee spout", "coffee outlet"], "kind": "surface_point", "gate_m": 0.030, "score": "xyz"},
    "handover": {"prompts": ["octagon marker", "beige marker"], "kind": "planar_disc", "gate_m": 0.030, "score": "xyz"},
    "tray":     {"prompts": ["tray", "wooden tray"], "kind": "planar_box", "gate_m": 0.050, "score": "xy"},
}
ALL_PROMPTS = [p for f in FAMILIES.values() for p in f["prompts"]]
# Provisional manipulation tolerances (NOT yet mechanics-verified): cup = xArm gripper 86 mm stroke - mug diameter,
# half each side; buttons = half a 10 mm cap (pitch 25.6 mm); handover/tray placement 15 mm; spout = cup-under-outlet.
MANIP_TOL_M = {"cup": 0.009, "button": 0.005, "panel": None, "spout": 0.010, "handover": 0.015, "tray": 0.015}
CHI2_2SIG = {1: 4.0, 2: 6.18, 3: 8.02}       # 95.45 % (the 1-D 2-sigma mass) quantiles of chi^2 with k dof
MAX_CANDIDATES = 4
AMBIG = ("partial", "cut_by_border", "below_min_range")
NEG = ("out_of_view", "occluded", "occluded_near")


# ----------------------------------------------------------------------------------------------- io
def load_episode(ep: Path):
    meta = json.load(open(ep / "meta.json"))
    steps = [json.loads(l) for l in open(ep / "steps.jsonl")]
    return meta, steps


def intr(meta, cam):
    k = meta["cameras"][cam]["K_color"]; W, H = meta["cameras"][cam]["size"]
    return CameraIntrinsics(k["fx"], k["fy"], k["cx"], k["cy"], W, H)


def make_frame(meta, st, npz, cam, i):
    T = np.asarray(st["T_world_cam"][cam], float)
    t = float(st["t_sensor"][cam]) if isinstance(st.get("t_sensor"), dict) else float(st["t_sim"])
    depth = npz[cam + "_aligned_mm"].astype(np.float32) / 1000.0
    return RGBDFrame("xarm_bimanual", cam, t, "sim", npz[cam + "_rgb"], depth, intr(meta, cam), T, t,
                     map_frame="world", optical_frame=cam + "_color_optical_frame", pose_sigma_m=0.002,
                     source={"calibration_id": meta.get("calibration_id", "unknown"), "episode": meta["episode"], "index": i})


def cache_name(cache: Path, i, cam):
    return cache / f"{i:06d}_{cam}.npz"


# ----------------------------------------------------------------------------------------------- stage 1: SAM 3
class Sam3Conn:
    """Minimal client for tools/perception/sam3_server.py (multiprocessing Listener, one connection at a time)."""
    def __init__(self, port, key, timeout_s=300.0):
        t0 = time.time(); last = None
        while time.time() - t0 < timeout_s:
            try:
                self.c = Client(("127.0.0.1", port), authkey=key); self.c.send("ping")
                if self.c.recv() == "pong":
                    return
            except Exception as ex:          # busy (other owner connected) or restarting: wait, never restart it
                last = ex; time.sleep(2.0)
        raise RuntimeError(f"SAM 3 server :{port} not reachable: {last}")

    def segment(self, rgb, prompts):
        self.c.send({"rgb": np.ascontiguousarray(rgb[..., :3], np.uint8), "concepts": list(prompts)})
        r = self.c.recv()
        if "error" in r:
            raise RuntimeError(r["error"])
        return r

    def close(self):
        try:
            self.c.close()
        except Exception:
            pass


def cmd_segment(a):
    ep = Path(a.episode); cache = Path(a.cache); cache.mkdir(parents=True, exist_ok=True)
    meta, steps = load_episode(ep)
    key = (os.environ.get("SAM3_SERVER_KEY") or open(os.path.expanduser("~/.config/crossbot/sam3_server.key")).read().strip()).encode()
    prompts = a.prompts.split("|") if a.prompts else ALL_PROMPTS
    todo = [(i, cam) for i in range(len(steps)) for cam in CAMS if a.force or not cache_name(cache, i, cam).exists()]
    print(f"segment: {len(todo)} images, prompts={prompts}", flush=True)
    conn = None
    for n, (i, cam) in enumerate(todo):
        if conn is None:
            conn = Sam3Conn(a.port, key)
        z = np.load(ep / "frames" / f"{i:06d}.npz")
        t0 = time.time(); r = conn.segment(z[cam + "_rgb"], prompts); rt = time.time() - t0
        dets = r["dets"]
        np.savez_compressed(cache_name(cache, i, cam),
                            concept=np.array([d["concept"] for d in dets], dtype=object),
                            score=np.array([d["score"] for d in dets], float),
                            box=np.array([d["box_xyxy"] for d in dets], float).reshape(-1, 4),
                            mask_bits=np.array([d["mask_bits"] for d in dets], dtype=object),
                            shape=np.array([480, 848] if not dets else list(dets[0]["shape"])),
                            latency_s=r["latency_s"], roundtrip_s=rt)
        if (n + 1) % 18 == 0:           # release the serial server between bursts so other owners can interleave
            conn.close(); conn = None; time.sleep(0.5)
            print(f"  {n + 1}/{len(todo)} last latency {r['latency_s']:.3f}s", flush=True)
    if conn:
        conn.close()
    (cache / "cache_meta.json").write_text(json.dumps({"prompts": prompts, "episode": meta["episode"], "port": a.port,
                                                         "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=1))
    print("SEGMENT_DONE", flush=True)


def load_dets(caches, i, cam):
    out, lat = [], 0.0
    for cache in (caches if isinstance(caches, (list, tuple)) else [caches]):
        d, l = _load_dets1(cache, i, cam); out += d; lat += l
    return out, lat


def _load_dets1(cache, i, cam):
    z = np.load(cache_name(cache, i, cam), allow_pickle=True)
    H, W = [int(x) for x in z["shape"]]
    out = []
    for c, s, b, mb in zip(z["concept"], z["score"], z["box"], z["mask_bits"]):
        m = np.unpackbits(np.asarray(mb, np.uint8).ravel())[: H * W].reshape(H, W).astype(bool)
        out.append({"concept": str(c), "score": float(s), "box": [float(x) for x in b], "mask": m})
    return out, float(z["latency_s"])


# ----------------------------------------------------------------------------------------------- eval-only labels
def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def labels(meta, st):
    """EVAL-ONLY privileged targets: family -> list of {name, point, samples (surface points for the visibility test),
    tol (depth agreement), min_vis (visible samples needed), yaw?}. Never passed to the estimator."""
    sc = meta["scene"]; f = meta["machine_pose"]["features"]; L = {}
    tgt = next(o for o in sc["objects"] if o["role"] == "target")
    op = st.get("object_pose") or {"pos": tgt["pos"], "quat": [1, 0, 0, 0]}
    R = quat_R(op["quat"]); p0 = np.asarray(op["pos"], float); r = tgt["dims"]["d"] / 2; h = tgt["dims"]["h"]
    ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    ring = lambda rad, zz: [p0 + R @ [rad * math.cos(t), rad * math.sin(t), zz] for t in ang]
    # rim ring only: mid-wall samples are hidden by the cup's own rim in top-down views (self-occlusion != occlusion)
    L["cup"] = [{"name": "rim", "point": p0 + R @ [0, 0, h], "samples": ring(r, h), "tol": 0.012, "min_vis": 4, "min_frac": 0.5}]
    L["button"] = [{"name": k, "point": np.asarray(p, float), "samples": [np.asarray(p, float)], "tol": 0.008, "min_vis": 1, "min_frac": 1.0}
                   for k, p in f["buttons"].items()]
    bp = np.mean([np.asarray(p, float) for p in f["buttons"].values()], 0)
    L["panel"] = [{"name": "button_row_centre", "point": bp, "samples": [np.asarray(p, float) for p in f["buttons"].values()],
                   "tol": 0.010, "min_vis": 3, "min_frac": 0.5}]
    sp = np.asarray(f["spout"], float)
    L["spout"] = [{"name": "outlet", "point": sp, "samples": [sp] + [sp + [0.008 * math.cos(t), 0.008 * math.sin(t), 0] for t in ang[::2]],
                   "tol": 0.010, "min_vis": 3, "min_frac": 0.4}]
    hs = sc["fixtures"]["handover_spot"]; hp = np.asarray(hs["pos"], float); rr = hs["radius"] * 0.7
    L["handover"] = [{"name": "marker", "point": hp, "samples": [hp] + [hp + [rr * math.cos(t), rr * math.sin(t), 0] for t in ang[::2]],
                      "tol": 0.015, "min_vis": 4, "min_frac": 0.5}]
    t = sc["fixtures"]["tray"]; c = np.asarray(t["pos"], float) + [0, 0, t["size"][2]]; yw = math.radians(t["yaw_deg"])
    Rz = np.array([[math.cos(yw), -math.sin(yw), 0], [math.sin(yw), math.cos(yw), 0], [0, 0, 1]])
    grid = [c + Rz @ [a * 0.4 * t["size"][0], b * 0.4 * t["size"][1], 0] for a in (-1, 0, 1) for b in (-1, 0, 1)]
    L["tray"] = [{"name": "top_centre", "point": c, "samples": grid, "tol": 0.012, "min_vis": 5, "min_frac": 0.5, "yaw": yw,
                  "size": sorted(t["size"][:2], reverse=True)}]
    return L


def project(T_wo, K, X):
    p = np.linalg.inv(T_wo) @ np.r_[X, 1.0]
    if p[2] <= 0.05:
        return None, float(p[2])
    return (K.fx * p[0] / p[2] + K.cx, K.fy * p[1] / p[2] + K.cy), float(p[2])


def visibility(frame, lab, margin=4):
    """Eval-only proxy: labelled surface samples inside the image whose aligned depth agrees within tol.
    visible: label point in the image AND >= min_vis samples agree AND visible/(visible+nearer-occluded) >= min_frac.
    NEGATIVES = out_of_view | occluded | occluded_near (depth invalid although the target lies beyond min-Z).
    partial | cut_by_border | below_min_range are ambiguous: excluded from the detection denominator and the negatives."""
    z = frame.depth_m; K = frame.intrinsics; T = frame.T_map_optical
    n_in = n_vis = 0; occl = invalid = 0
    for X in lab["samples"]:
        uv, zc = project(T, K, X)
        if uv is None or not (margin <= uv[0] < K.width - margin and margin <= uv[1] < K.height - margin):
            continue
        n_in += 1
        d = float(z[int(uv[1]), int(uv[0])])
        if not np.isfinite(d) or d <= 0:
            invalid += 1
        elif abs(d - zc) <= lab["tol"]:
            n_vis += 1
        elif d < zc - lab["tol"]:
            occl += 1
    uv, zc = project(T, K, lab["point"])
    in_img = uv is not None and margin <= uv[0] < K.width - margin and margin <= uv[1] < K.height - margin
    frac = n_vis / (n_vis + occl) if (n_vis + occl) else 0.0     # deeper-than-sample pixels (seen past a thin rim) are uninformative
    if n_in == 0:
        state = "out_of_view"
    elif not in_img or n_in < 0.5 * len(lab["samples"]):
        state = "cut_by_border" if n_vis else "out_of_view"
    elif n_vis >= lab["min_vis"] and frac >= lab.get("min_frac", 0.4):
        state = "visible"
    elif n_vis > 0:
        state = "partial"                 # partly occluded (e.g. an arm over the cup): ambiguous, reported separately
    elif occl >= invalid:
        state = "occluded"
    elif zc > frame.depth_model.min_m + 0.01:
        state = "occluded_near"           # depth invalid although the target is beyond min-Z: an occluder inside min-Z
    else:
        state = "below_min_range"         # target itself closer than the D435i min-Z: visible in RGB, unmeasurable
    return {"state": state, "n_samples_in_view": n_in, "n_visible": n_vis, "n_occluded": occl, "n_invalid_depth": invalid,
            "visible_frac": round(frac, 3),
            "label_px": [round(float(uv[0]), 1), round(float(uv[1]), 1)] if in_img else None, "range_m": round(zc, 4)}


# ----------------------------------------------------------------------------------------------- stage 2: evaluate
def mask_iou(a, b):
    i = np.logical_and(a, b).sum(); u = np.logical_or(a, b).sum()
    return float(i) / max(float(u), 1.0)


def family_candidates(dets, fam):
    c = sorted([d for d in dets if d["concept"] in FAMILIES[fam]["prompts"]], key=lambda d: -d["score"])
    keep = []
    for d in c:                                  # cross-prompt duplicates of the same region
        if all(mask_iou(d["mask"], k["mask"]) < 0.5 for k in keep):
            keep.append(d)
    return keep


def pose_err(fam, o, lab):
    e = o.position - lab["point"]
    if FAMILIES[fam]["score"] == "xy":
        return e[:2], np.asarray(o.cov6, float)[:2, :2], float(e[2])
    return e, np.asarray(o.cov6, float)[:3, :3], float(e[2])


def score_pose(fam, o, lab):
    e, C, ez = pose_err(fam, o, lab)
    sig = np.sqrt(np.diag(C))
    d2 = float(e @ np.linalg.solve(C + np.eye(len(e)) * 1e-12, e))
    r = {"label": lab["name"], "err_m": float(np.linalg.norm(e)), "err_vec_mm": [round(1000 * float(x), 2) for x in e],
         "err_z_mm": round(1000 * ez, 2), "sigma_mm": [round(1000 * float(s), 2) for s in sig], "maha2": d2,
         "nsig": [float(abs(e[k]) / max(sig[k], 1e-9)) for k in range(len(e))]}
    if "yaw" in lab and o.estimator == "planar_box":
        yaw = math.atan2(o.T_np[1, 0], o.T_np[0, 0]); dd = (yaw - lab["yaw"]) % math.pi
        r["yaw_err_deg"] = round(math.degrees(min(dd, math.pi - dd)), 2)
        r["size_err_mm"] = [round(1000 * (o.dims_m[k] - lab["size"][k]), 1) for k in range(2)]
    return r


def eval_family(frame, dets, fam, labs):
    """Label-free selection, then scoring and a separate label-assisted stage diagnosis."""
    spec = FAMILIES[fam]; cands = family_candidates(dets, fam)
    vis = [visibility(frame, l) for l in labs]
    poses, errs = [], []
    t0 = time.time()
    for d in cands[: (MAX_CANDIDATES if fam != "button" else 12)]:
        try:
            o = M.estimate_pose(frame, d["mask"], d["concept"], spec["kind"], provenance={"sam3_score": round(d["score"], 3)})
            poses.append((d, o))
        except (FrameRejected, ValueError, np.linalg.LinAlgError) as ex:
            errs.append(f"{type(ex).__name__}: {str(ex)[:80]}")
        if poses and fam != "button":
            break                                   # deployable: highest-scoring mask with a geometric pose
    est_s = time.time() - t0
    out = []
    if fam == "button":                             # many instances: each accepted pose -> nearest button label
        matched = {}
        for d, o in poses:
            best = min(((score_pose(fam, o, l), j) for j, l in enumerate(labs)), key=lambda t: t[0]["err_m"])
            sc, j = best
            tp = sc["err_m"] <= spec["gate_m"]
            if tp and (j not in matched or sc["err_m"] < matched[j][0]["err_m"]):
                matched[j] = (sc, d, o)
            elif not tp:
                out.append({"kind": "fp", "label_vis": vis[j]["state"], "score": d["score"], "prompt": d["concept"], **sc})
        for j, l in enumerate(labs):
            rec = {"label": l["name"], "vis": vis[j]}
            if j in matched:
                sc, d, o = matched[j]
                rec.update({"kind": "tp" if vis[j]["state"] == "visible" else ("accepted_on_ambiguous" if vis[j]["state"] in AMBIG
                            else "accepted_on_negative"), "score": d["score"],
                            "prompt": d["concept"], "quality": list(o.quality), **sc})
            else:
                rec["kind"] = "fn" if vis[j]["state"] == "visible" else ("miss_on_ambiguous" if vis[j]["state"] in AMBIG else "tn")
            out.append(rec)
        return out, len(cands), est_s, errs, poses
    l, v = labs[0], vis[0]
    rec = {"label": l["name"], "vis": v, "n_candidates": len(cands), "geometry_errors": errs}
    if poses:
        d, o = poses[0]; sc = score_pose(fam, o, l)
        rec.update({"score": d["score"], "prompt": d["concept"], "quality": list(o.quality), "n_points": o.n_points,
                    "dims_mm": [round(1000 * x, 1) for x in o.dims_m], **sc})
        if v["state"] == "visible":
            rec["kind"] = "tp" if sc["err_m"] <= spec["gate_m"] else "fp_wrong_location"
        elif v["state"] in AMBIG:
            rec["kind"] = "accepted_on_ambiguous"
        else:
            rec["kind"] = "fp_on_negative"           # e.g. spout accepted while the outlet is occluded
    else:
        rec["kind"] = "fn" if v["state"] == "visible" else ("miss_on_ambiguous" if v["state"] in AMBIG else "tn")
    # label-assisted DIAGNOSIS (reported, never used for selection)
    if v["label_px"] is not None:
        u, vv = int(v["label_px"][0]), int(v["label_px"][1])
        hit = [k for k, d in enumerate(cands) if d["mask"][max(0, vv - 6):vv + 7, max(0, u - 6):u + 7].any()]
        rec["diag"] = ("no_mask" if not cands else "mask_misses_label" if not hit else
                       "top_mask_not_on_label" if hit[0] != 0 else "geometry_rejected" if not poses else
                       "pose_error" if rec.get("kind") != "tp" else "ok")
    else:
        rec["diag"] = "label_out_of_view"
    return [rec], len(cands), est_s, errs, poses


def viewpoint_groups(steps, cam, pos_tol=0.01, rot_tol_deg=2.0):
    """Cluster frames by the camera's capture pose; a group = one viewpoint (burst frames share it)."""
    gid, reps = [], []
    for st in steps:
        T = np.asarray(st["T_world_cam"][cam], float); g = None
        for k, R in enumerate(reps):
            dang = math.degrees(math.acos(max(-1, min(1, (np.trace(R[:3, :3].T @ T[:3, :3]) - 1) / 2))))
            if np.linalg.norm(R[:3, 3] - T[:3, 3]) < pos_tol and dang < rot_tol_deg:
                g = k; break
        if g is None:
            reps.append(T); g = len(reps) - 1
        gid.append(f"{cam}#{g}")
    return gid


def range_bin(r):
    return "<=0.28m" if r <= 0.28 else ("0.28-0.42m" if r <= 0.42 else ("0.42-0.70m" if r <= 0.70 else ">0.70m"))


def coverage(rows, alpha=1.0):
    """Per-group-averaged fraction within 2 sigma: per axis and joint (chi^2 95.45 %). alpha scales the covariance."""
    if not rows:
        return None
    by = {}
    for r in rows:
        k = len(r["nsig"]); by.setdefault(r["group"], []).append(
            ([n / math.sqrt(alpha) <= 2.0 for n in r["nsig"]], r["maha2"] / alpha <= CHI2_2SIG[k]))
    jt = float(np.mean([np.mean([float(j) for _, j in v]) for v in by.values()]))
    dims = {len(a) for v in by.values() for a, _ in v}
    ax = (None if len(dims) != 1 else           # pooled xy + xyz families: joint coverage only
          [round(float(x), 3) for x in np.mean([np.mean([[float(x) for x in a] for a, _ in v], 0) for v in by.values()], 0)])
    return {"per_axis": ax, "joint": round(jt, 3), "n_groups": len(by), "n_frames": len(rows)}


def fit_alpha(rows):
    """Covariance multiplier so that 95.45 % of training groups' (group-median) joint d^2 fall inside chi^2(2 sigma)."""
    if not rows:
        return None
    g = {}
    for r in rows:
        g.setdefault(r["group"], []).append(r["maha2"] / CHI2_2SIG[len(r["nsig"])])
    q = [float(np.median(v)) for v in g.values()]
    return max(1.0, float(np.quantile(q, 0.9545))) if len(q) > 1 else max(1.0, q[0])


def calibration(rows):
    groups = sorted({r["group"] for r in rows})
    res = {"raw": coverage(rows), "n_groups": len(groups),
           "sharpness": {"nsig_joint_p50": round(float(np.median([math.sqrt(r["maha2"] / len(r["nsig"])) for r in rows])), 3),
                         "note": "median per-axis-equivalent normalised error; << 1 means the covariance is conservative"}}
    if len(groups) < 2:
        res["held_out"] = "insufficient viewpoint groups (need >= 2)"
        return res
    held, alphas = [], {}
    for g in groups:                                    # leave-one-VIEWPOINT-out
        tr = [r for r in rows if r["group"] != g]; te = [r for r in rows if r["group"] == g]
        a = fit_alpha(tr); alphas[g] = round(a, 3)
        for r in te:
            held.append({**r, "maha2": r["maha2"] / a, "nsig": [n / math.sqrt(a) for n in r["nsig"]]})
    res["leave_one_viewpoint_out"] = {"alpha_per_fold": alphas, "coverage": coverage(held)}
    res["alpha_all"] = round(fit_alpha(rows), 3)
    bins = sorted({r["rbin"] for r in rows})
    if len(bins) > 1:                                   # distance extrapolation: train on other ranges, test one
        ex = {}
        for b in bins:
            tr = [r for r in rows if r["rbin"] != b]; te = [r for r in rows if r["rbin"] == b]
            a = fit_alpha(tr)
            ex[b] = {"alpha_train": round(a, 3), "coverage": coverage(te, a)}
        res["leave_one_range_out"] = ex
    return res


def apply_overrides(a):
    for item in (a.prompts or []):
        fam, ps = item.split("=", 1); FAMILIES[fam]["prompts"] = ps.split("|")
    fams = a.only.split(",") if getattr(a, "only", "") else list(FAMILIES)
    return fams


def collect_rows(ep, caches, fams, ov_dir=None):
    meta, steps = load_episode(ep)
    groups = {cam: viewpoint_groups(steps, cam) for cam in CAMS}
    rows, lat, ov_keys, ov_written = [], [], set(), []
    for i, st in enumerate(steps):
        z = np.load(ep / "frames" / f"{i:06d}.npz"); labs_all = labels(meta, st)
        pv = st.get("perception_validation") or {}
        for cam in CAMS:
            dets, l = load_dets(caches, i, cam); lat.append(l)
            fr = make_frame(meta, st, z, cam, i)
            frame_poses = []
            for fam in fams:
                recs, ncand, est_s, errs, poses = eval_family(fr, dets, fam, labs_all[fam])
                frame_poses += [(fam, d, o) for d, o in poses[:1 if fam != "button" else 12]]
                for r in recs:
                    lab = next((x for x in labs_all[fam] if x["name"] == r.get("label")), labs_all[fam][0])
                    rng = r["vis"]["range_m"] if "vis" in r else project(fr.T_map_optical, fr.intrinsics, lab["point"])[1]
                    rows.append({"i": i, "cam": cam, "fam": fam, "group": groups[cam][i], "phase": st.get("phase"),
                                 "active_view": pv.get("camera") == cam, "active_concept": pv.get("concept"),
                                 "range_m": round(float(rng), 4), "rbin": range_bin(rng), "est_s": round(est_s, 3), **r})
            if ov_dir is None:
                continue
            key = (groups[cam][i], cam)
            if pv.get("camera") == cam and key not in ov_keys:
                ov_keys.add(key)
                name = f"{pv.get('concept')}_{cam}_{int(round(100 * (pv.get('requested_distance_m') or 0))):02d}cm_f{i:03d}.jpg"
                overlay(ov_dir / name, fr, frame_poses, labs_all, title=f"{pv.get('concept')} view, {cam}, frame {i}")
                ov_written.append(name)
            if cam == "bird_eye" and i in (0, 30, 60):
                name = f"bird_eye_f{i:03d}.jpg"
                overlay(ov_dir / name, fr, frame_poses, labs_all, title=f"bird_eye, frame {i} ({pv.get('concept')} phase)")
                ov_written.append(name)
    return meta, rows, lat, ov_written


def cmd_evaluate(a):
    ep = Path(a.episode); caches = [Path(os.path.expanduser(c)) for c in a.cache.split(",")]; out = Path(a.out)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    fams = apply_overrides(a)
    meta, rows, lat, ov_written = collect_rows(ep, caches, fams, out / "overlays")
    with open(out / "records.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    S = summarize(rows, lat, fams, sum(len(json.load(open(c / "cache_meta.json"))["prompts"]) for c in caches))
    S["provenance"] = provenance(ep, caches, meta, a)
    S["overlays"] = ov_written
    (out / "results.json").write_text(json.dumps(S, indent=1))
    print("EVAL_DONE", json.dumps(S["headline"], indent=1), flush=True)


def cmd_prompt_study(a):
    """Vocabulary selection WITHOUT test leakage: per held-out viewpoint group, choose the prompt with the best mean
    per-group detection rate on the OTHER groups (tie: fewer accepted negatives), then score it on the held-out group."""
    ep = Path(a.episode); caches = [Path(os.path.expanduser(c)) for c in a.cache.split(",")]; fam = a.family
    per = {}
    for p in a.candidates.split("|"):
        FAMILIES[fam]["prompts"] = [p]
        _, rows, _, _ = collect_rows(ep, caches, [fam])
        g = {}
        for r in rows:
            d = g.setdefault(r["group"], {"vis": 0, "tp": 0, "neg": 0, "fp_neg": 0})
            if r["vis"]["state"] == "visible":
                d["vis"] += 1; d["tp"] += r["kind"] == "tp"
            elif r["vis"]["state"] in NEG:
                d["neg"] += 1; d["fp_neg"] += r["kind"] in ("fp_on_negative", "accepted_on_negative")
        per[p] = g
    groups = sorted({k for g in per.values() for k, d in g.items() if d["vis"]})
    rate = lambda p, gs: float(np.mean([per[p][x]["tp"] / per[p][x]["vis"] for x in gs])) if gs else 0.0
    fpn = lambda p, gs: sum(per[p][x]["fp_neg"] for x in per[p] if x not in gs)
    lovo = {}
    for h in groups:
        tr = [x for x in groups if x != h]
        best = max(per, key=lambda p: (rate(p, tr), -fpn(p, [h])))
        lovo[h] = {"chosen": best, "train_rate": round(rate(best, tr), 3), "heldout_rate": round(per[best][h]["tp"] / per[best][h]["vis"], 3)}
    res = {"family": fam, "candidates": list(per), "groups_with_visible_target": groups,
           "per_prompt": {p: {"mean_group_rate": round(rate(p, groups), 3),
                              "accepted_on_negatives": sum(d["fp_neg"] for d in per[p].values()),
                              "per_group": {k: d for k, d in per[p].items() if d["vis"] or d["fp_neg"]}} for p in per},
           "leave_one_viewpoint_out": lovo,
           "heldout_mean_rate": round(float(np.mean([v["heldout_rate"] for v in lovo.values()])), 3) if lovo else None}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(res, indent=1))
    print("PROMPT_STUDY", json.dumps({k: res[k] for k in ("leave_one_viewpoint_out", "heldout_mean_rate")}, indent=1), flush=True)


def summarize(rows, lat, fams=None, n_prompts=None):
    S = {"schema": "crossbot-perception/validation-v3-eval/1", "families": {}, "headline": {}}
    lat = sorted(lat)
    S["sam3_latency_s"] = {"p50": round(lat[len(lat) // 2], 3), "p95": round(lat[int(0.95 * (len(lat) - 1))], 3),
                           "n_images": len(lat), "prompts_per_image": n_prompts or len(ALL_PROMPTS),
                           "note": "server-side SAM 3 time per image, summed over the merged caches' prompt sets"}
    for fam in (fams or list(FAMILIES)):
        R = [r for r in rows if r["fam"] == fam and r.get("kind") != "fp"]
        FPx = [r for r in rows if r["fam"] == fam and r.get("kind") == "fp"]
        F = {"prompts": FAMILIES[fam]["prompts"], "estimator": FAMILIES[fam]["kind"], "tp_gate_mm": 1000 * FAMILIES[fam]["gate_m"],
             "scored_dims": FAMILIES[fam]["score"], "manip_tol_mm": None if MANIP_TOL_M[fam] is None else 1000 * MANIP_TOL_M[fam]}
        per = {}
        for cam in CAMS:
            for rb in sorted({r["rbin"] for r in R if r["cam"] == cam and r["rbin"]}):
                rr = [r for r in R if r["cam"] == cam and r["rbin"] == rb]
                pos = [r for r in rr if r["vis"]["state"] == "visible"]; neg = [r for r in rr if r["vis"]["state"] in NEG]
                tp = [r for r in pos if r["kind"] == "tp"]
                d = {"n": len(rr), "n_visible": len(pos), "n_groups_visible": len({r["group"] for r in pos}),
                     "detection_rate": round(len(tp) / len(pos), 3) if pos else None,
                     "kinds": _count(r["kind"] for r in rr), "vis_states": _count(r["vis"]["state"] for r in rr),
                     "diag": _count(r.get("diag", "-") for r in rr if "diag" in r),
                     "accepted_on_negatives": sum(1 for r in neg if r["kind"] in ("fp_on_negative", "accepted_on_negative"))}
                if tp:
                    e = np.array([1000 * r["err_m"] for r in tp])
                    d.update({"err_mm_p50": round(float(np.median(e)), 1), "err_mm_p90": round(float(np.percentile(e, 90)), 1),
                              "err_mm_max": round(float(e.max()), 1), "err_z_mm_p50": round(float(np.median([r["err_z_mm"] for r in tp])), 1),
                              "sigma_mm_p50": [round(float(x), 1) for x in np.median([r["sigma_mm"] for r in tp], 0)]})
                    if MANIP_TOL_M[fam]:
                        d["within_manip_tol"] = round(float(np.mean(e <= 1000 * MANIP_TOL_M[fam])), 3)
                    ye = [r["yaw_err_deg"] for r in tp if "yaw_err_deg" in r]
                    if ye:
                        d["yaw_err_deg_p50"] = round(float(np.median(ye)), 2)
                per[f"{cam}|{rb}"] = d
        F["per_camera_range"] = per
        F["false_positive_extra_instances"] = len(FPx)
        tp_all = [r for r in R if r["kind"] == "tp"]
        F["calibration"] = calibration(tp_all) if tp_all else "no true positives"
        pos_all = [r for r in R if r["vis"]["state"] == "visible"]; neg_all = [r for r in R if r["vis"]["state"] in NEG]
        amb = [r for r in R if r["vis"]["state"] in AMBIG]
        F["totals"] = {"n_visible": len(pos_all), "n_tp": len(tp_all),
                       "detection_rate": round(len(tp_all) / len(pos_all), 3) if pos_all else None,
                       "n_visible_groups": len({r["group"] for r in pos_all}),
                       "n_negatives": len(neg_all), "accepted_on_negatives": sum(1 for r in neg_all if r["kind"] in ("fp_on_negative", "accepted_on_negative")),
                       "wrong_location_on_visible": sum(1 for r in pos_all if r["kind"] == "fp_wrong_location"),
                       "negative_vis_states": _count(r["vis"]["state"] for r in neg_all),
                       "ambiguous": {"n": len(amb), "states": _count(r["vis"]["state"] for r in amb),
                                     "accepted": sum(1 for r in amb if r["kind"] == "accepted_on_ambiguous")},
                       "accepted_on_negatives_by_prompt": _count(r.get("prompt") for r in neg_all
                                                                 if r["kind"] in ("fp_on_negative", "accepted_on_negative"))}
        S["families"][fam] = F
    tp_pool = [r for r in rows if r.get("kind") == "tp" and r["fam"] != "panel"]   # panel label = button-row centre, not the panel
    S["calibration_pooled_all_families"] = calibration([{**r, "group": r["fam"] + "@" + r["group"]} for r in tp_pool])
    for fam, F in S["families"].items():
        t = F["totals"]; c = F["calibration"]
        S["headline"][fam] = {"detection_rate_visible": t["detection_rate"], "n_visible": t["n_visible"],
                              "n_visible_viewpoints": t["n_visible_groups"], "accepted_on_negatives": t["accepted_on_negatives"],
                              "n_negatives": t["n_negatives"],
                              "raw_joint_within_2sigma": c["raw"]["joint"] if isinstance(c, dict) else None,
                              "heldout_joint_within_2sigma": (c.get("leave_one_viewpoint_out") or {}).get("coverage", {}).get("joint")
                              if isinstance(c, dict) else None}
    return S


def _count(it):
    d = {}
    for x in it:
        d[x] = d.get(x, 0) + 1
    return d


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def provenance(ep, caches, meta, a):
    import subprocess
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "crossbot", "tools"], capture_output=True, text=True).stdout.strip())
    return {"episode": meta["episode"], "episode_dir": str(ep), "capture_source": "laptop IDS-TWIN-LAB-02 "
            "C:/Users/Dhruv/robotics/wt/datagen-pipeline/runs/datagen/perception_validation_v3 (sha256-verified copy)",
            "manifest_sha256": _sha(ep / "manifest.json"), "meta_sha256": _sha(ep / "meta.json"), "steps_sha256": _sha(ep / "steps.jsonl"),
            "source": meta.get("source"), "calibration_id": meta.get("calibration_id"),
            "labels": "privileged sim truth, evaluation only (target_source=privileged); never estimator input",
            "excluded_from_training": True, "validation_fixture_override": meta["scene"].get("validation_fixture_override"),
            "segmenter": "SAM 3 image model via tools/perception/sam3_server.py :18741 (confidence 0.4, server-side)",
            "sam3_caches": [{"dir": str(c), **json.load(open(c / "cache_meta.json"))} for c in caches],
            "family_prompts": {f: v["prompts"] for f, v in FAMILIES.items()}, "repo_head": head, "repo_code_dirty": dirty, "script_sha256": _sha(__file__),
            "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


# ----------------------------------------------------------------------------------------------- overlays
FCOL = {"cup": (40, 200, 90), "button": (255, 60, 60), "panel": (255, 170, 0), "spout": (0, 210, 210),
        "handover": (60, 120, 255), "tray": (200, 90, 220)}


def overlay(path, fr, poses, labs_all, title=""):
    from PIL import Image, ImageDraw
    a = fr.rgb.copy()
    for fam, d, o in poses:
        c = np.array(FCOL[fam]); a[d["mask"]] = (0.55 * a[d["mask"]] + 0.45 * c).astype(np.uint8)
    im = Image.fromarray(a); dr = ImageDraw.Draw(im); K = fr.intrinsics; T = fr.T_map_optical
    for fam, labs in labs_all.items():
        for l in labs:
            uv, _ = project(T, K, l["point"])
            if uv and 0 <= uv[0] < K.width and 0 <= uv[1] < K.height:
                x, y = uv
                dr.line([x - 6, y - 6, x + 6, y + 6], fill=(255, 255, 255), width=2); dr.line([x - 6, y + 6, x + 6, y - 6], fill=(255, 255, 255), width=2)
    for fam, d, o in poses:
        uv, _ = project(T, K, o.position)
        if not uv:
            continue
        x, y = uv; s = 1000 * float(np.linalg.norm(o.sigma_pos_m))
        dr.ellipse([x - 5, y - 5, x + 5, y + 5], outline=FCOL[fam], width=3)
        dr.text((x + 7, y - 13), f"{fam} {d['score']:.2f} s={s:.0f}mm", fill=(0, 0, 0))
    dr.rectangle([0, 0, 848, 16], fill=(0, 0, 0)); dr.text((4, 2), title + "  (white X = eval-only label; mask/circle = perceived)", fill=(255, 255, 255))
    im.save(path, quality=88)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("segment"); s.add_argument("--episode", required=True); s.add_argument("--cache", required=True)
    s.add_argument("--port", type=int, default=18741); s.add_argument("--force", action="store_true")
    s.add_argument("--prompts", default="", help="'|'-separated; default = every family's prompts")
    e = sub.add_parser("evaluate"); e.add_argument("--episode", required=True); e.add_argument("--out", required=True)
    e.add_argument("--cache", required=True, help="comma-separated SAM 3 cache dirs (detections are merged)")
    e.add_argument("--prompts", action="append", help="override: family=p1|p2 (repeatable)")
    e.add_argument("--only", default="", help="comma-separated families")
    p = sub.add_parser("prompt-study"); p.add_argument("--episode", required=True); p.add_argument("--cache", required=True)
    p.add_argument("--family", required=True); p.add_argument("--candidates", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"segment": cmd_segment, "evaluate": cmd_evaluate, "prompt-study": cmd_prompt_study}[a.cmd](a)


if __name__ == "__main__":
    main()
