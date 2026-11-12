"""E3 object-memory experiment for strategy S6 (persistent object tracks vs stateless re-detection; containment).

Design note: docs/strategies/S6.md; pre-registration: docs/strategies/S6_PREREG.md. Three conditions, each a
configuration of the real perception path (PerceptionPipeline -> geometry.measure_object -> ObjectAssociator):

  stateless               AssociationConfig(tracking="stateless")       memory of the current capture instant only
  persistent              AssociationConfig()                            main behaviour (persistent world-frame tracks)
  persistent+containment  AssociationConfig(containment=True, ...)       + OCC4M-style containment edges
  diagnostics: persistent+motion, persistent+containment+motion (process_noise_m_s=MOTION_Q, fixed a priori)

Metrics (score_episode; ground truth enters ONLY here, never the pipeline):
  * ID switches (CLEAR-MOT): per ground-truth object, a switch when its matched hypothesis id (after following merges)
    differs from the id it was last matched to. Matching per scoring instant and concept: optimal assignment on planar
    distance, gated at match_gate_m (0.10 m).
  * Position error: planar (xy) distance memory position - ground truth for matched pairs, by ground-truth state.
  * PRA, persistent referent accuracy (our definition, after OCC4M's memory-success criterion e_mem < 5 cm with identity
    constraints, App. C; OCC4M itself does not name a "PRA" metric): every ground-truth object is bound to the
    hypothesis it is first matched to (its referent). At every later scoring instant (visible or not) the query "where
    is that object?" is answered by the bound referent (after merges) and is correct iff that referent still exists
    and its reported position (containment-inferred while contained) is within pra_tol_m (0.05 m, planar) of the
    ground truth. Reported overall and by ground-truth state (visible / occluded / out_of_view / contained; non-visible
    split into displaced-while-unseen or not).
  * Final memory success: OCC4M-style episode success at the last instant (all referents correct).

Synthetic scenes (controlled occlusion / relocation / identical-object / containment generator): ray-cast boxes on a
table seen by one simulated D435i-like camera (depth noise from DepthModel.sigma_z), detections = visible instance
pixels with a fixed miss model (no segmenter). Evidence class "synthetic bench" in every table."""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from crossbot.perception import (AssociationConfig, CameraIntrinsics, DepthModel, Detection2D, ObjectAssociator,
                                 PerceptionPipeline, PipelineConfig, RGBDFrame)
from crossbot.perception.geometry import project

SCHEMA = "crossbot-e3/v1"
MATCH_GATE_M = 0.10
PRA_TOL_M = 0.05
STATES = ("visible", "occluded", "out_of_view", "contained")


# ------------------------------------------------------------------------------------------------- conditions
def condition_config(name: str, container_concepts: Sequence[str] = ()) -> AssociationConfig:
    if name == "stateless":
        return AssociationConfig(tracking="stateless")
    if name == "persistent":
        return AssociationConfig()
    if name == "persistent+containment":
        return AssociationConfig(containment=True, container_concepts=tuple(container_concepts))
    # secondary diagnostics (pre-registered): main's persistent tracker has no motion model; these add random-walk
    # process noise fixed a priori at MOTION_Q (not tuned) to separate persistence from motion handling
    if name == "persistent+motion":
        return AssociationConfig(process_noise_m_s=MOTION_Q)
    if name == "persistent+containment+motion":
        return AssociationConfig(containment=True, container_concepts=tuple(container_concepts), process_noise_m_s=MOTION_Q)
    raise ValueError(f"unknown S6 condition {name!r}")


MOTION_Q = 0.10       # m/sqrt(s): 1-sigma 4.5 cm per 0.2 s step, the order of a hand/arm-moved object's step (a priori)
PRIMARY_CONDITIONS = ("stateless", "persistent", "persistent+containment")
DIAGNOSTIC_CONDITIONS = ("persistent+motion", "persistent+containment+motion")
CONDITIONS = PRIMARY_CONDITIONS + DIAGNOSTIC_CONDITIONS


# ------------------------------------------------------------------------------------------------- scoring
def _assign(cost: np.ndarray) -> List[Tuple[int, int]]:
    """Minimum-cost assignment (rows <= ~8 here). scipy when available, else exhaustive."""
    if cost.size == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(cost)
        return list(zip(r.tolist(), c.tolist()))
    except Exception:
        n, m = cost.shape
        best, bp = None, []
        if n <= m:
            for perm in itertools.permutations(range(m), n):
                v = sum(cost[i, perm[i]] for i in range(n))
                if best is None or v < best:
                    best, bp = v, [(i, perm[i]) for i in range(n)]
        else:
            for perm in itertools.permutations(range(n), m):
                v = sum(cost[perm[j], j] for j in range(m))
                if best is None or v < best:
                    best, bp = v, [(perm[j], j) for j in range(m)]
        return bp


def score_episode(records: List[Dict[str, Any]], match_gate_m: float = MATCH_GATE_M, pra_tol_m: float = PRA_TOL_M) -> Dict[str, Any]:
    """records: one per scoring instant: {"t", "gt": [{gid, concept, pos, state, displaced}], "mem": [{entity_id,
    concept, position_m}], "resolve": {entity_id: current id or None}}. Returns counts + per-pair rows."""
    last_id: Dict[str, str] = {}
    bound: Dict[str, str] = {}
    introduced: set = set()
    idsw = 0; matches = 0; fn = 0; fp = 0; n_gt = 0
    pos_rows: List[Dict[str, Any]] = []
    pra_rows: List[Dict[str, Any]] = []
    sw_rows: List[Dict[str, Any]] = []
    for rec in records:
        res = rec.get("resolve", {})
        gts = rec["gt"]
        for g in gts:
            if g["state"] == "visible":
                introduced.add(g["gid"])
        mem = rec["mem"]
        mem_by_id = {m["entity_id"]: m for m in mem}
        used_mem = set()
        for concept in sorted({g["concept"] for g in gts} | {m["concept"] for m in mem}):
            G = [g for g in gts if g["concept"] == concept and g["gid"] in introduced]
            M = [m for m in mem if m["concept"] == concept]
            n_gt += len(G)
            if not G or not M:
                fn += len(G); fp += len(M); continue
            C = np.array([[float(np.linalg.norm(np.asarray(g["pos"][:2]) - np.asarray(m["position_m"][:2]))) for m in M] for g in G])
            pairs = [(i, j) for i, j in _assign(np.where(C <= match_gate_m, C, 1e3)) if C[i, j] <= match_gate_m]
            mg = set()
            for i, j in pairs:
                g, m = G[i], M[j]; mg.add(i); used_mem.add(m["entity_id"]); matches += 1
                eid = m["entity_id"]
                prev = last_id.get(g["gid"])
                if prev is not None:
                    prev_now = res.get(prev, prev)
                    if prev_now != eid:
                        idsw += 1
                        sw_rows.append({"t": rec["t"], "gid": g["gid"], "from": prev, "to": eid, "state": g["state"]})
                last_id[g["gid"]] = eid
                bound.setdefault(g["gid"], eid)
                pos_rows.append({"t": rec["t"], "gid": g["gid"], "state": g["state"], "displaced": bool(g.get("displaced")),
                                 "err_xy_m": float(C[i, j])})
            fn += len(G) - len(mg)
            fp += len(M) - len(pairs)
        for g in gts:
            if g["gid"] not in bound:
                continue
            ref = res.get(bound[g["gid"]], bound[g["gid"]] if bound[g["gid"]] in mem_by_id else None)
            m = mem_by_id.get(ref) if ref else None
            err = None if m is None else float(np.linalg.norm(np.asarray(g["pos"][:2]) - np.asarray(m["position_m"][:2])))
            pra_rows.append({"t": rec["t"], "gid": g["gid"], "state": g["state"], "displaced": bool(g.get("displaced")),
                             "referent": bound[g["gid"]], "answered_by": ref, "err_xy_m": err,
                             "correct": bool(err is not None and err < pra_tol_m)})
    final_t = records[-1]["t"] if records else None
    final = [r for r in pra_rows if r["t"] == final_t]
    return {"idsw": idsw, "matches": matches, "fn": fn, "fp": fp, "gt_instances": n_gt,
            "mota": (1.0 - (fn + fp + idsw) / n_gt) if n_gt else None,
            "final_memory_success": bool(final) and all(r["correct"] for r in final),
            "pos_rows": pos_rows, "pra_rows": pra_rows, "switches": sw_rows}


def _q(v, q):
    return None if not v else float(np.percentile(v, q))


def aggregate(scores: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pool per-episode scores of one condition (and scenario)."""
    pos = [r for s in scores for r in s["pos_rows"]]; pra = [r for s in scores for r in s["pra_rows"]]
    out = {"episodes": len(scores), "idsw_total": int(sum(s["idsw"] for s in scores)),
           "idsw_per_episode": float(np.mean([s["idsw"] for s in scores])) if scores else None,
           "episodes_with_idsw": int(sum(s["idsw"] > 0 for s in scores)),
           "matches": int(sum(s["matches"] for s in scores)), "fn": int(sum(s["fn"] for s in scores)),
           "fp": int(sum(s["fp"] for s in scores)), "gt_instances": int(sum(s["gt_instances"] for s in scores)),
           "final_memory_success": float(np.mean([s["final_memory_success"] for s in scores])) if scores else None}
    out["mota"] = (1.0 - (out["fn"] + out["fp"] + out["idsw_total"]) / out["gt_instances"]) if out["gt_instances"] else None
    e = [r["err_xy_m"] for r in pos]
    out["pos_err_xy_m"] = {"n": len(e), "median": _q(e, 50), "p90": _q(e, 90)}
    out["pos_err_xy_m_by_state"] = {st: {"n": len(v), "median": _q(v, 50), "p90": _q(v, 90)}
                                    for st in STATES for v in [[r["err_xy_m"] for r in pos if r["state"] == st]] if v}
    out["pra"] = {"n": len(pra), "acc": float(np.mean([r["correct"] for r in pra])) if pra else None}
    by = {}
    for st in STATES:
        v = [r["correct"] for r in pra if r["state"] == st]
        if v:
            by[st] = {"n": len(v), "acc": float(np.mean(v))}
    nv = [r for r in pra if r["state"] != "visible"]
    for flag, key in ((True, "not_visible_displaced"), (False, "not_visible_in_place")):
        v = [r["correct"] for r in nv if r["displaced"] == flag]
        if v:
            by[key] = {"n": len(v), "acc": float(np.mean(v))}
    out["pra_by_state"] = by
    return out


def bootstrap_diff(a: List[Dict[str, Any]], b: List[Dict[str, Any]], key: Callable[[Dict[str, Any]], float],
                   n: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Paired episode bootstrap of mean(key(b)) - mean(key(a)) over the same seeds (a, b aligned by index)."""
    rng = np.random.default_rng(seed)
    va = np.array([key(x) for x in a], float); vb = np.array([key(x) for x in b], float)
    ok = np.isfinite(va) & np.isfinite(vb); va, vb = va[ok], vb[ok]
    if len(va) == 0:
        return {"n": 0}
    d = vb - va
    bs = [float(np.mean(d[rng.integers(0, len(d), len(d))])) for _ in range(n)]
    return {"n": int(len(d)), "mean_diff": float(np.mean(d)), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def episode_pra(score: Dict[str, Any], states: Optional[Sequence[str]] = None) -> float:
    rows = [r for r in score["pra_rows"] if states is None or r["state"] in states]
    return float(np.mean([r["correct"] for r in rows])) if rows else float("nan")


# ------------------------------------------------------------------------------------------------- synthetic scenes
W, H = 320, 180
KS = CameraIntrinsics(616.92 * W / 848, 616.92 * W / 848, W / 2.0, H / 2.0, W, H)
DMS = DepthModel()
TABLE_TOP = 0.90
COLORS = {"red cube": (200, 30, 30), "green cube": (30, 170, 40), "grey cover": (150, 150, 158), "panel": (95, 70, 50)}
CUBE = 0.05
COVER = (0.09, 0.09, 0.10)
DT = 0.2


def look_at(eye, target, up=(0, 0, 1)) -> np.ndarray:
    eye, target, up = map(lambda v: np.asarray(v, float), (eye, target, up))
    z = target - eye; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4); T[:3, :3] = np.stack([x, y, z], 1); T[:3, 3] = eye
    return T


CAM_HOME = look_at((0.0, -0.70, 1.45), (0.0, 0.05, TABLE_TOP))
CAM_AWAY = look_at((0.0, -0.70, 1.45), (1.6, -0.9, TABLE_TOP))


@dataclass
class Obj:
    gid: str
    concept: str
    center: Tuple[float, float]
    z0: float                  # bottom height
    size: Tuple[float, float, float]
    query: bool = True
    contained_by: Optional[str] = None

    def box(self):
        cx, cy = self.center; sx, sy, sz = self.size
        return (cx - sx / 2, cy - sy / 2, self.z0), (cx + sx / 2, cy + sy / 2, self.z0 + sz)

    def gt_pos(self):
        """Ground-truth reference point: geometric centre of the box (scored in xy only)."""
        return (self.center[0], self.center[1], self.z0 + self.size[2] / 2)


def render(T: np.ndarray, objs: Sequence[Obj], rng: np.random.Generator):
    v, u = np.mgrid[0:KS.height, 0:KS.width]
    d_cam = np.stack([(u - KS.cx) / KS.fx, (v - KS.cy) / KS.fy, np.ones_like(u, float)], -1).reshape(-1, 3)
    R, o = T[:3, :3], T[:3, 3]
    d = d_cam @ R.T
    tbest = np.full(len(d), np.inf); lab = np.full(len(d), -1)
    boxes = [((-0.6, -0.4, 0.0), (0.6, 0.45, TABLE_TOP))] + [ob.box() for ob in objs]
    for k, (lo, hi) in enumerate(boxes):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo - o) / d; t2 = (hi - o) / d
        tn = np.nanmax(np.minimum(t1, t2), 1); tf = np.nanmin(np.maximum(t1, t2), 1)
        hit = (tn <= tf) & (tf > 0) & (tn > 0) & (tn < tbest)
        tbest[hit] = tn[hit]; lab[hit] = k - 1           # -1 = table
    with np.errstate(divide="ignore", invalid="ignore"):
        tfl = -o[2] / d[:, 2]
    hit = (tfl > 0) & (tfl < tbest); tbest[hit] = tfl[hit]; lab[hit] = -2      # floor
    z = np.where(np.isfinite(tbest), tbest, 0.0)
    z = z + rng.normal(0, 1, z.shape) * DMS.sigma_z(z)
    z[(z < DMS.min_m) | (z > DMS.max_m)] = 0.0
    lab = lab.reshape(KS.height, KS.width)
    rgb = np.empty((KS.height, KS.width, 3), float)
    rgb[...] = (110, 110, 115)
    rgb[lab == -1] = (180, 160, 130)
    for k, ob in enumerate(objs):
        rgb[lab == k] = COLORS.get(ob.concept, (120, 120, 120))
    rgb = np.clip(rgb + rng.normal(0, 6, rgb.shape), 0, 255).astype(np.uint8)
    return z.reshape(KS.height, KS.width).astype(np.float32), lab, rgb


def detect(lab: np.ndarray, objs: Sequence[Obj], rng: np.random.Generator, p_miss: float = 0.10,
           p_miss_partial: float = 0.40, min_px: int = 40, partial_px: int = 120) -> List[Detection2D]:
    out = []
    for k, ob in enumerate(objs):
        if not ob.query:
            continue
        m = lab == k
        n = int(m.sum())
        if n < min_px or rng.random() < (p_miss_partial if n < partial_px else p_miss):
            continue
        ys, xs = np.nonzero(m)
        out.append(Detection2D(ob.concept, float(rng.uniform(0.55, 0.95)), (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())),
                               m, None, None, "synthetic-visible-pixels"))
    rng.shuffle(out)
    return out


def _lerp(a, b, s):
    return (a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s)


def _arc(a, b, s, side):
    """Swap path a->b bulging sideways by `side` metres (perpendicular), so two movers do not collide."""
    p = _lerp(a, b, s)
    dx, dy = b[0] - a[0], b[1] - a[1]; L = math.hypot(dx, dy) or 1.0
    k = side * math.sin(math.pi * s)
    return (p[0] - dy / L * k, p[1] + dx / L * k)


def _xy(rng, xr=(-0.30, 0.30), yr=(-0.05, 0.25)):
    return (float(rng.uniform(*xr)), float(rng.uniform(*yr)))


def _sep(rng, n, min_d, **kw):
    for _ in range(1000):
        P = [_xy(rng, **kw) for _ in range(n)]
        if all(math.dist(P[i], P[j]) >= min_d for i in range(n) for j in range(i + 1, n)):
            return P
    raise RuntimeError("could not place objects")


def _cube(gid, concept, xy):
    return Obj(gid, concept, xy, TABLE_TOP, (CUBE, CUBE, CUBE))


def _cover(gid, xy, z0=TABLE_TOP, contained=None):
    return Obj(gid, "grey cover", xy, z0, COVER)


def scenario_occlusion(rng):
    r, g = _sep(rng, 2, 0.20, yr=(0.05, 0.25))
    hold = int(rng.integers(0, 2)) * 10        # half the episodes: the panel stops in front for 10 steps
    steps = []; x0 = r[0] - 0.45; py = r[1] - 0.13
    n = 44 + hold
    for i in range(n):
        k = i - 8
        if k < 0:
            px = x0
        elif hold and k >= 10 and k < 10 + hold:
            px = x0 + 0.045 * 10
        else:
            kk = k if (not hold or k < 10) else k - hold
            px = x0 + 0.045 * kk
        objs = [_cube("red", "red cube", r), _cube("green", "green cube", g),
                Obj("panel", "panel", (px, py), TABLE_TOP, (0.22, 0.02, 0.30), query=False)]
        steps.append({"cam": CAM_HOME, "objects": objs})
    return steps, ("red cube", "green cube"), ()


def scenario_away_relocate(rng):
    r, g = _sep(rng, 2, 0.20)
    relocate = bool(rng.random() < 0.5)
    for _ in range(1000):
        ang = rng.uniform(0, 2 * math.pi); dist = rng.uniform(0.20, 0.35)
        r2 = (r[0] + dist * math.cos(ang), r[1] + dist * math.sin(ang))
        if -0.35 <= r2[0] <= 0.35 and -0.08 <= r2[1] <= 0.30 and math.dist(r2, g) >= 0.15:
            break
    steps = []
    for i in range(40):
        cam = CAM_AWAY if 10 <= i < 25 else CAM_HOME
        rp = r2 if (relocate and i >= 16) else r
        steps.append({"cam": cam, "objects": [_cube("red", "red cube", rp), _cube("green", "green cube", g)]})
    return steps, ("red cube", "green cube"), ()


def scenario_visible_move(rng):
    r, g = _sep(rng, 2, 0.20)
    for _ in range(1000):
        ang = rng.uniform(0, 2 * math.pi); dist = rng.uniform(0.25, 0.35)
        r2 = (r[0] + dist * math.cos(ang), r[1] + dist * math.sin(ang))
        if -0.35 <= r2[0] <= 0.35 and -0.08 <= r2[1] <= 0.30 and math.dist(r2, g) >= 0.12:
            break
    speed = rng.uniform(0.02, 0.05)
    nmove = max(2, int(math.ceil(dist / speed)))
    steps = []
    for i in range(10 + nmove + 12):
        s = min(1.0, max(0.0, (i - 10) / nmove))
        steps.append({"cam": CAM_HOME, "objects": [_cube("red", "red cube", _lerp(r, r2, s)), _cube("green", "green cube", g)]})
    return steps, ("red cube", "green cube"), ()


def scenario_identical_swap(rng):
    for _ in range(1000):
        a = _xy(rng, xr=(-0.25, 0.25)); ang = rng.uniform(0, math.pi); d = rng.uniform(0.18, 0.28)
        b = (a[0] + d * math.cos(ang), a[1] + d * math.sin(ang))
        if -0.32 <= b[0] <= 0.32 and -0.08 <= b[1] <= 0.30:
            break
    nmove = int(rng.integers(10, 18)); side = float(rng.uniform(0.06, 0.10))
    steps = []
    for i in range(10 + nmove + 10):
        s = min(1.0, max(0.0, (i - 10) / nmove))
        steps.append({"cam": CAM_HOME, "objects": [_cube("cubeA", "red cube", _arc(a, b, s, side)), _cube("cubeB", "red cube", _arc(b, a, s, side))]})
    return steps, ("red cube",), ()


def scenario_cover_shuffle(rng):
    """OCC4M T4: a red cube is covered by one of three identical covers, the covers are shuffled, the cover is lifted."""
    y = float(rng.uniform(0.02, 0.20)); x0 = float(rng.uniform(-0.22, -0.14))
    P = [(x0 + 0.18 * k, y) for k in range(3)]
    k_red = int(rng.integers(0, 3))
    pos = list(P)
    steps = []

    def snap(cover_z, pos, red_under=True):
        objs = []
        for k in range(3):
            z0 = cover_z if k == k_red else TABLE_TOP
            objs.append(_cover(f"cover{k}", pos[k], z0))
        red = _cube("red", "red cube", pos[k_red])
        red.contained_by = "cover%d" % k_red if (red_under and cover_z <= TABLE_TOP + 1e-9) else None
        return objs + [red]
    for i in range(8):                          # cover k_red hovers 0.15 m above the cube
        steps.append({"cam": CAM_HOME, "objects": snap(TABLE_TOP + 0.15, pos)})
    for i in range(4):                          # lowers over it
        steps.append({"cam": CAM_HOME, "objects": snap(TABLE_TOP + 0.15 * (1 - (i + 1) / 4), pos)})
    for _ in range(3):
        steps.append({"cam": CAM_HOME, "objects": snap(TABLE_TOP, pos)})
    for sw in range(2):                         # two random pair swaps, arcs on opposite sides
        i1, i2 = sorted(rng.choice(3, 2, replace=False).tolist())
        a, b = pos[i1], pos[i2]; nmove = int(rng.integers(8, 13))
        for j in range(nmove):
            s = (j + 1) / nmove
            p = list(pos); p[i1] = _arc(a, b, s, 0.10); p[i2] = _arc(b, a, s, 0.10)
            steps.append({"cam": CAM_HOME, "objects": snap(TABLE_TOP, p)})
        pos[i1], pos[i2] = b, a
        for _ in range(3):
            steps.append({"cam": CAM_HOME, "objects": snap(TABLE_TOP, pos)})
    for i in range(4):                          # lift the containing cover
        steps.append({"cam": CAM_HOME, "objects": snap(TABLE_TOP + 0.15 * (i + 1) / 4, pos)})
    for _ in range(6):
        steps.append({"cam": CAM_HOME, "objects": snap(TABLE_TOP + 0.15, pos)})
    return steps, ("red cube", "grey cover"), ("grey cover",)


def scenario_cover_carry(rng):
    """A cube is covered, the cover slides 0.2-0.3 m with the cube inside, then lifts; a second cover stays put."""
    c0, g, dec = _sep(rng, 3, 0.18, xr=(-0.25, 0.25))
    for _ in range(1000):
        ang = rng.uniform(0, 2 * math.pi); dist = rng.uniform(0.20, 0.30)
        c1 = (c0[0] + dist * math.cos(ang), c0[1] + dist * math.sin(ang))
        if -0.32 <= c1[0] <= 0.32 and -0.08 <= c1[1] <= 0.30 and math.dist(c1, g) >= 0.14 and math.dist(c1, dec) >= 0.14:
            break
    nmove = int(rng.integers(8, 14))
    steps = []

    def snap(z, c):
        red = _cube("red", "red cube", c)
        red.contained_by = "cover0" if z <= TABLE_TOP + 1e-9 else None
        return [_cover("cover0", c, z), _cover("cover1", dec), _cube("green", "green cube", g), red]
    for i in range(8):
        steps.append({"cam": CAM_HOME, "objects": snap(TABLE_TOP + 0.15, c0)})
    for i in range(4):
        steps.append({"cam": CAM_HOME, "objects": snap(TABLE_TOP + 0.15 * (1 - (i + 1) / 4), c0)})
    for _ in range(3):
        steps.append({"cam": CAM_HOME, "objects": snap(TABLE_TOP, c0)})
    for j in range(nmove):
        steps.append({"cam": CAM_HOME, "objects": snap(TABLE_TOP, _lerp(c0, c1, (j + 1) / nmove))})
    for _ in range(3):
        steps.append({"cam": CAM_HOME, "objects": snap(TABLE_TOP, c1)})
    for i in range(4):
        steps.append({"cam": CAM_HOME, "objects": snap(TABLE_TOP + 0.15 * (i + 1) / 4, c1)})
    for _ in range(6):
        steps.append({"cam": CAM_HOME, "objects": snap(TABLE_TOP + 0.15, c1)})
    return steps, ("red cube", "green cube", "grey cover"), ("grey cover",)


SCENARIOS: Dict[str, Callable] = {
    "occlusion": scenario_occlusion,
    "away_relocate": scenario_away_relocate,
    "visible_move": scenario_visible_move,
    "identical_swap": scenario_identical_swap,
    "cover_shuffle": scenario_cover_shuffle,
    "cover_carry": scenario_cover_carry,
}


def _gt_state(ob: Obj, k: int, lab: np.ndarray, T: np.ndarray, min_px: int = 40) -> str:
    if int((lab == k).sum()) >= min_px:
        return "visible"
    if ob.contained_by:
        return "contained"
    u, v, z = project(T, KS, ob.gt_pos())
    if np.isfinite(u) and z > 0 and 0 <= u < KS.width and 0 <= v < KS.height and DMS.min_m <= z <= DMS.max_m:
        return "occluded"
    return "out_of_view"


def _instrument(assoc: ObjectAssociator) -> Dict[str, float]:
    """Accumulate wall time spent in association calls (not geometry) for the latency metric."""
    acc = {"s": 0.0}
    for name in ("associate", "check_missing", "merge_duplicates", "note_frame", "begin_frame"):
        fn = getattr(assoc, name)

        def wrap(*a, _fn=fn, **k):
            t0 = time.perf_counter()
            try:
                return _fn(*a, **k)
            finally:
                acc["s"] += time.perf_counter() - t0
        setattr(assoc, name, wrap)
    return acc


def snapshot(assoc: ObjectAssociator, t: float, seen_ids: set) -> Tuple[List[dict], Dict[str, Optional[str]]]:
    rows = assoc.query(None, t, include_stale=True)
    mem = [{"entity_id": r["entity_id"], "concept": r["concept"], "position_m": r["position_m"], "status": r["status"],
            "location_source": r["location_source"]} for r in rows]
    seen_ids |= {r["entity_id"] for r in rows}
    return mem, {e: assoc.resolve(e) for e in seen_ids}


def run_synthetic_episode(scenario: str, seed: int, condition: str, keep_records: bool = False) -> Dict[str, Any]:
    """One episode: identical scene, noise and detections for every condition (same seed)."""
    scene_rng = np.random.default_rng([seed, 1])
    steps, concepts, containers = SCENARIOS[scenario](scene_rng)
    noise_rng = np.random.default_rng([seed, 2])
    assoc = ObjectAssociator(condition_config(condition, containers))
    acc = _instrument(assoc)
    pipe = PerceptionPipeline(associator=assoc, cfg=PipelineConfig(save_artifacts=False))
    records = []; seen_ids: set = set(); last_vis: Dict[str, Tuple[float, float]] = {}
    events_by_kind: Dict[str, int] = {}
    for i, st in enumerate(steps):
        t = 1000.0 + i * DT
        objs = st["objects"]; T = st["cam"]
        depth, lab, rgb = render(T, objs, noise_rng)
        dets = detect(lab, objs, noise_rng)
        fr = RGBDFrame("synth", "cam", t, "sim", rgb, depth, KS, T, t, "world", "cam_color_optical_frame", t, DMS, 0.002,
                       {"kind": "e3-synthetic", "scenario": scenario, "seed": seed, "idx": i})
        pipe.process(fr, concepts, detections=dets)
        gt = []
        for k, ob in enumerate(objs):
            if not ob.query:
                continue
            state = _gt_state(ob, k, lab, T)
            p = ob.gt_pos()
            displaced = False
            if state == "visible":
                last_vis[ob.gid] = (p[0], p[1])
            elif ob.gid in last_vis:
                displaced = math.dist(last_vis[ob.gid], p[:2]) > PRA_TOL_M
            gt.append({"gid": ob.gid, "concept": ob.concept, "pos": list(p), "state": state, "displaced": displaced})
        mem, res = snapshot(assoc, t, seen_ids)
        records.append({"t": t, "gt": gt, "mem": mem, "resolve": res, "n_det": len(dets)})
    for ev in assoc.events:
        events_by_kind[ev["kind"]] = events_by_kind.get(ev["kind"], 0) + 1
    sc = score_episode(records)
    out = {"schema": SCHEMA, "evidence_class": "synthetic bench", "scenario": scenario, "seed": seed, "condition": condition,
           "steps": len(steps), "assoc_ms_per_step": 1000.0 * acc["s"] / max(1, len(steps)), "events": events_by_kind,
           "score": sc}
    if keep_records:
        out["records"] = records
    return out
