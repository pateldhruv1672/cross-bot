"""G1 delivery stance from the PERCEIVED target table (HB-1, coordinator 16:5x under Dhruv 04:14: robots deliver wherever tables
are; tables are never moved). Replaces the layout's fixed robot_pose (kept as the labelled baseline in cafe_controller).

compute_stance(points, table_prior, seat_xy, ...):
  1. table: minimum-area rectangle of the robot's own lidar/depth points on the table top (top height +-4 cm, near the prior);
     the prior (map / semantic size) is used only if too few points see the top (listed as a fallback);
  2. candidates: for each edge, ordered by distance to the guest's seat (nearest edge first), stances every 0.10 m along the
     edge (0.10 m in from the corners), pelvis STANCE_D from the edge on the outward normal, facing the table;
  3. checks at the stance with the carrying footprint (robot + tray + hands, pelvis frame x -0.15..0.465, y +-0.33):
     - non-target furniture: footprint edge >= 0.10 m + noise (carryingTray), and pelvis stop disk >= 0.50 m + noise
       (stanceNearOtherFurniture);
     - unmapped points (people / unknown, not explained by the static prior map): footprint edge >= 0.30 m + noise;
     - final straight approach from the pre-stance: the swept footprint keeps >= 0.10 m + noise from non-target furniture and
       >= 0.30 m + noise from unmapped points; the target table is exempt only on this final slow approach and at the stance.
  The first candidate that passes is returned; if none passes: {"ok": False, "reason": "no safe stance", per-candidate numbers}.
Numbers are robot-sensed (live points); truth is never used here.
"""
import math

import numpy as np

STANCE_D = 0.512        # pelvis to table edge: the validated pickup stance (walk-in-3 r1), placement mirrors it
FOOT = (-0.15, 0.465, -0.33, 0.33)   # carrying footprint in the pelvis frame: x back, x front (tray front), y right, y left
NOISE = 0.03            # live lidar/depth 2-sigma (added in full)


def _rect_corners(c, size, yaw):
    ca, sa = math.cos(yaw), math.sin(yaw); hx, hy = size[0] / 2.0, size[1] / 2.0
    return np.array([[c[0] + ca * x - sa * y, c[1] + sa * x + ca * y] for x, y in ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy))])


def perceive_table(points, prior, top_h, band=0.04, near=0.6, min_pts=40):
    """prior: {"centre": [x, y], "size": [sx, sy], "yaw_deg": deg} (map prior). Returns the rectangle and its source."""
    import cv2
    P = np.asarray(points, float)
    pc = np.asarray(prior["centre"], float); ps = np.asarray(prior["size"], float); pyaw = math.radians(prior.get("yaw_deg", 0.0))
    R = max(ps) / 2.0 + near
    m = (np.abs(P[:, 2] - top_h) < band) & (np.linalg.norm(P[:, :2] - pc, axis=1) < R) if len(P) else np.zeros(0, bool)
    T = P[m, :2] if len(P) else np.zeros((0, 2))
    out = {"n_top_points": int(len(T)), "prior": {"centre": pc.round(3).tolist(), "size": ps.round(3).tolist(), "yaw_deg": round(math.degrees(pyaw), 1)}}
    if len(T) >= min_pts:
        (cx, cy), (w, h), ang = cv2.minAreaRect(T.astype(np.float32))
        yaw = math.radians(ang)
        # express in the prior's axis convention (size[0] along the yaw direction)
        cand = []
        for k in range(4):
            yk = yaw + k * math.pi / 2; sz = (w, h) if k % 2 == 0 else (h, w)
            d = abs((yk - pyaw + math.pi / 2) % math.pi - math.pi / 2)
            cand.append((d, yk, sz))
        d, yk, sz = min(cand, key=lambda c_: c_[0])
        cover = (sz[0] / ps[0], sz[1] / ps[1])
        out.update({"centre": [round(cx, 3), round(cy, 3)], "size": [round(sz[0], 3), round(sz[1], 3)], "yaw_deg": round(math.degrees(yk), 2),
                    "coverage_of_prior": [round(cover[0], 2), round(cover[1], 2)]})
        if min(cover) >= 0.8:
            out["source"] = "perceived (lidar/depth table-top points, minimum-area rectangle)"
            if min(cover) < 1.0:                       # sparse top points under-cover the edges: perceived centre/yaw, prior (known) size
                out["size"] = [round(max(sz[0], ps[0]), 3), round(max(sz[1], ps[1]), 3)]
                out["source"] += "; size from the map prior (perceived rectangle smaller)"
            return out
        # partial view: keep the perceived visible edges, prior size (extend away from the robot-visible side is not known) -> prior pose
        out["source"] = "prior pose (perceived rectangle covers < 80% of the prior size)"
    else:
        out["source"] = "prior pose (too few table-top points)"
    out.update({"centre": pc.round(3).tolist(), "size": ps.round(3).tolist(), "yaw_deg": round(math.degrees(pyaw), 2)})
    return out


def footprint_poly(x, y, yaw, foot=FOOT):
    ca, sa = math.cos(yaw), math.sin(yaw)
    return np.array([[x + ca * fx - sa * fy, y + sa * fx + ca * fy] for fx, fy in ((foot[0], foot[2]), (foot[1], foot[2]), (foot[1], foot[3]), (foot[0], foot[3]))])


def dist_points_to_poly(pts, poly):
    """Signed distance (negative inside) from each 2D point to a convex polygon."""
    if len(pts) == 0:
        return np.zeros(0)
    P = np.asarray(pts, float)[:, :2]; n = len(poly)
    d = np.full(len(P), np.inf); inside = np.ones(len(P), bool)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]; ab = b - a; L2 = float(ab @ ab)
        t = np.clip(((P - a) @ ab) / L2, 0, 1); q = a + t[:, None] * ab
        d = np.minimum(d, np.linalg.norm(P - q, axis=1))
        cr = ab[0] * (P[:, 1] - a[1]) - ab[1] * (P[:, 0] - a[0])
        inside &= cr >= 0
    return np.where(inside, -d, d)


def candidates(table, seat_xy, d=STANCE_D, step=0.10, corner=0.10):
    c = np.asarray(table["centre"], float); sz = table["size"]; yaw = math.radians(table["yaw_deg"])
    ux = np.array([math.cos(yaw), math.sin(yaw)]); uy = np.array([-math.sin(yaw), math.cos(yaw)])
    edges = []
    for name, n, half_along, along, half_n in (("+x", ux, sz[1] / 2, uy, sz[0] / 2), ("-x", -ux, sz[1] / 2, uy, sz[0] / 2),
                                               ("+y", uy, sz[0] / 2, ux, sz[1] / 2), ("-y", -uy, sz[0] / 2, ux, sz[1] / 2)):
        mid = c + n * half_n
        dist_seat = float(np.linalg.norm(np.asarray(seat_xy) - mid)) if seat_xy is not None else 0.0
        # distance from the seat to the edge segment
        ts = np.clip((np.asarray(seat_xy) - mid) @ along, -half_along, half_along) if seat_xy is not None else 0.0
        dseg = float(np.linalg.norm(np.asarray(seat_xy) - (mid + along * ts))) if seat_xy is not None else 0.0
        edges.append((dseg, name, n, mid, along, half_along))
    edges.sort(key=lambda e: e[0])
    out = []
    for rank, (dseg, name, n, mid, along, half_along) in enumerate(edges):
        span = max(0.0, half_along - corner)
        offs = np.arange(-span, span + 1e-9, step) if span > 0 else np.array([0.0])
        pts = []
        for o in offs:
            edge_pt = mid + along * o
            st = edge_pt + n * d
            heading = math.degrees(math.atan2(-n[1], -n[0]))
            seat_d = float(np.linalg.norm(np.asarray(seat_xy) - edge_pt)) if seat_xy is not None else 0.0
            pts.append({"edge": name, "edge_rank": rank, "edge_to_seat_m": round(dseg, 3), "offset_m": round(float(o), 3), "stance": [round(float(st[0]), 3), round(float(st[1]), 3), round(heading, 1)],
                        "edge_point": [round(float(edge_pt[0]), 3), round(float(edge_pt[1]), 3)], "place_to_seat_m": round(seat_d, 3), "normal": [round(float(n[0]), 4), round(float(n[1]), 4)]})
        pts.sort(key=lambda s: s["place_to_seat_m"])
        out += pts
    return out


def check(cand, table_poly, pts_furniture, pts_unmapped, pre_d=None, noise=NOISE):
    x, y, hd = cand["stance"]; yaw = math.radians(hd)
    poly = footprint_poly(x, y, yaw)
    tp = np.asarray(table_poly)
    # non-target furniture = furniture points not on the target table (table points are exempt at the final approach/stance)
    F = np.asarray(pts_furniture, float).reshape(-1, 2) if len(pts_furniture) else np.zeros((0, 2))
    if len(F):
        F = F[dist_points_to_poly(F, tp) > 0.04]
    U = np.asarray(pts_unmapped, float).reshape(-1, 2) if len(pts_unmapped) else np.zeros((0, 2))
    r = {}
    r["furniture_footprint_m"] = round(float(dist_points_to_poly(F, poly).min()), 3) if len(F) else None
    r["furniture_pelvis_m"] = round(float(np.linalg.norm(F - [x, y], axis=1).min()), 3) if len(F) else None
    r["unmapped_footprint_m"] = round(float(dist_points_to_poly(U, poly).min()), 3) if len(U) else None
    fails = []
    if r["furniture_footprint_m"] is not None and r["furniture_footprint_m"] < 0.10 + noise:
        fails.append(f"footprint {r['furniture_footprint_m']} m to non-target furniture < {0.10 + noise:.2f}")
    if r["furniture_pelvis_m"] is not None and r["furniture_pelvis_m"] < 0.50 + noise:
        fails.append(f"pelvis {r['furniture_pelvis_m']} m to non-target furniture < {0.50 + noise:.2f} (stop disk)")
    if r["unmapped_footprint_m"] is not None and r["unmapped_footprint_m"] < 0.30 + noise:
        fails.append(f"footprint {r['unmapped_footprint_m']} m to unmapped points (people) < {0.30 + noise:.2f}")
    if pre_d is not None:
        n = np.asarray(cand["normal"]); sweep_f = np.inf; sweep_u = np.inf
        for s in np.arange(0.0, pre_d - STANCE_D + 1e-9, 0.05):
            pp = footprint_poly(x + n[0] * s, y + n[1] * s, yaw)
            if len(F): sweep_f = min(sweep_f, float(dist_points_to_poly(F, pp).min()))
            if len(U): sweep_u = min(sweep_u, float(dist_points_to_poly(U, pp).min()))
        r["approach_furniture_m"] = None if sweep_f == np.inf else round(sweep_f, 3)
        r["approach_unmapped_m"] = None if sweep_u == np.inf else round(sweep_u, 3)
        if sweep_f < 0.10 + noise:
            fails.append(f"approach sweep {sweep_f:.3f} m to non-target furniture < {0.10 + noise:.2f}")
        if sweep_u < 0.30 + noise:
            fails.append(f"approach sweep {sweep_u:.3f} m to unmapped points < {0.30 + noise:.2f}")
    r["ok"] = not fails; r["fails"] = fails
    return r


def pre_stance(cand, free_fn, d_min=0.80, d_max=2.2, step=0.05):
    """Nearest point on the stance's outward normal (>= d_min from the edge) that the route planner's inflated map leaves free."""
    n = np.asarray(cand["normal"]); e = np.asarray(cand["edge_point"])
    for dd in np.arange(d_min, d_max + 1e-9, step):
        q = e + n * dd
        if free_fn(q):
            return {"pre": [round(float(q[0]), 3), round(float(q[1]), 3)], "pre_d": round(float(dd), 3)}
    return None


def compute_stance(points, table_prior, top_h, seat_xy, unmapped_fn, free_fn, max_candidates=200, prior_xy=None, centre_only=False, near_stance=None, near_m=0.5, people_xy=None):
    """points: Nx3 own lidar/depth points (world/lab frame from the robot's estimate). unmapped_fn(xy)->bool mask of points the
    static prior map does not explain (people/unknown). free_fn(xy)->bool for the route planner's inflated map."""
    tab = perceive_table(points, table_prior, top_h)
    tpoly = _rect_corners(tab["centre"], tab["size"], math.radians(tab["yaw_deg"]))
    P = np.asarray(points, float)
    body = P[(P[:, 2] > 0.10) & (P[:, 2] < 1.80)] if len(P) else np.zeros((0, 3))
    um = unmapped_fn(body[:, :2]) if len(body) else np.zeros(0, bool)
    F, U = body[~um, :2], body[um, :2]
    n_live_f = int(len(F))
    if prior_xy is not None and len(prior_xy):          # layered prior map (occupied cells) as furniture where the scan does not see
        F = np.vstack([F, np.asarray(prior_xy, float)[:, :2]])
    if people_xy is not None and len(people_xy):        # occupied seats (shared memory / run setup): a seated person as a 0.35 m disk (same radius the live scan uses)
        th_ = np.linspace(0, 2 * math.pi, 24, endpoint=False); ring_ = np.c_[np.cos(th_), np.sin(th_)] * 0.35
        U = np.vstack([U] + [np.asarray(s_, float)[None, :2] + ring_ for s_ in people_xy])
    # the target table itself (perceived outline and its prior outline, + 8 cm for map cells and noise) is not "other furniture"
    ppoly = _rect_corners(table_prior["centre"], table_prior["size"], math.radians(table_prior.get("yaw_deg", 0.0)))
    if len(F):
        F = F[(dist_points_to_poly(F, tpoly) > 0.08) & (dist_points_to_poly(F, ppoly) > 0.08)]
    tried = []
    cands_ = candidates(tab, seat_xy)
    if centre_only:          # placing under the top: centre of each edge only (table legs sit at the corners)
        cands_ = [c_ for c_ in cands_ if abs(c_.get("offset_m", 0.0)) < 0.02]
    if near_stance is not None:   # re-perception refines the chosen edge; it never switches to another side of the table
        ns_ = np.asarray(near_stance[:2], float); hd_ = float(near_stance[2])
        cands_ = [c_ for c_ in cands_ if np.linalg.norm(np.asarray(c_["stance"][:2]) - ns_) < near_m
                  and abs((c_["stance"][2] - hd_ + 180.0) % 360.0 - 180.0) < 30.0]
    for cnd in cands_[:max_candidates]:
        pre = pre_stance(cnd, free_fn)
        if pre is None:
            tried.append({**cnd, "ok": False, "fails": ["no free pre-stance on the outward normal within 2.2 m"]}); continue
        r = check(cnd, tpoly, F, U, pre_d=pre["pre_d"])
        tried.append({**cnd, **pre, **r})
        if r["ok"]:
            return {"ok": True, "table": tab, "stance": cnd["stance"], "pre": pre["pre"], "pre_d": pre["pre_d"], "chosen": tried[-1],
                    "n_tried": len(tried), "rejected": [t for t in tried[:-1]][-12:], "n_points": {"furniture_live": n_live_f, "furniture_with_prior": int(len(F)), "unmapped": int(len(U))}}
    best = sorted(tried, key=lambda t_: len(t_.get("fails", [])))[:6]
    return {"ok": False, "reason": "no safe stance", "table": tab, "n_tried": len(tried), "closest": best,
            "n_points": {"furniture_live": n_live_f, "furniture_with_prior": int(len(F)), "unmapped": int(len(U))}}



def rule_route(start, goal, sigma, margin=0.10, node_step=0.25, max_leg=6.0, turn_cost=0.3, max_leg_soft=None, long_penalty=3.0, node_extra=0.0):
    """Route under the passing rule (coordinator 17:0x reading of Dhruv's furnitureAndTarget): straight legs whose cells are free
    at 0.3 m + sigma + margin (passing furniture at <= 0.2 m/s), joined only at turn points free at 0.5 m + sigma + margin
    (stop disk: every heading change is an in-place turn there); start and goal (pre-stance) free at the stop-disk inflation.
    Returns {"ok", "route": [[x, y], ...], "legs", "turn_points", "inflation_pass_m", "inflation_stop_m"} or
    {"ok": False, "reason": "no route under the rule", "tightest": ...}."""
    import heapq
    from crossbot.robots.g1 import carry_route as CR
    ip, is_ = 0.30 + sigma + margin, 0.50 + sigma + margin
    Mp, Ms = CR.load_map(ip), CR.load_map(is_)

    def free(M, q):
        r, c = CR._cell(M, q)
        return 0 <= r < M["free"].shape[0] and 0 <= c < M["free"].shape[1] and bool(M["free"][r, c])
    out = {"inflation_pass_m": round(ip, 3), "inflation_stop_m": round(is_, 3), "stop_point_extra_m": node_extra, "sigma_m": round(float(sigma), 3)}
    if not free(Ms, start):
        return {**out, "ok": False, "reason": "no route under the rule", "why": "start not free at the stop-disk inflation", "tightest": tightest_point([start], [], sigma, margin)}
    if not free(Ms, goal):
        return {**out, "ok": False, "reason": "no route under the rule", "why": "pre-stance not free at the stop-disk inflation", "tightest": tightest_point([goal], [], sigma, margin)}
    H, W = Ms["free"].shape
    xs = np.arange(Ms["origin"][0], Ms["origin"][0] + W * Ms["res"], node_step); ys = np.arange(Ms["origin"][1], Ms["origin"][1] + H * Ms["res"], node_step)
    Mn = CR.load_map(is_ + node_extra) if node_extra else Ms      # intermediate stops keep extra slack (arrival error tolerance)
    N = np.array([tuple(start), tuple(goal)] + [(float(x), float(y)) for x in xs for y in ys if free(Mn, (x, y))])

    def seg_free(a, b):
        L = float(np.linalg.norm(b - a)); n = max(2, int(L / (Mp["res"] * 0.5)))
        return all(free(Mp, a + (b - a) * s) for s in np.linspace(0, 1, n))
    dist, prev, pq, done = {0: 0.0}, {}, [(0.0, 0)], set()
    while pq:
        d0, i = heapq.heappop(pq)
        if i in done:
            continue
        done.add(i)
        if i == 1:
            break
        dd = np.linalg.norm(N - N[i], axis=1)
        for j in np.where((dd < max_leg) & (dd > 1e-6))[0]:
            j = int(j)
            if j in done:
                continue
            nd = d0 + dd[j] + turn_cost + (long_penalty * max(0.0, dd[j] - max_leg_soft) if max_leg_soft else 0.0)
            if nd < dist.get(j, 1e18) and seg_free(N[i], N[j]):
                dist[j] = nd; prev[j] = i; heapq.heappush(pq, (nd, j))
    if 1 not in prev:
        # tightest point: the straight start-goal leg and the cells around it, as numbers
        return {**out, "ok": False, "reason": "no route under the rule", "why": f"no chain of straight legs ({len(N)} turn-point candidates)",
                "tightest": tightest_point([start, goal], [[start, goal]], sigma, margin)}
    path = [1]
    while path[-1] != 0:
        path.append(prev[path[-1]])
    P = [[round(float(v), 3) for v in N[k]] for k in path[::-1]]
    ll = [round(float(np.linalg.norm(np.subtract(P[k + 1], P[k]))), 3) for k in range(len(P) - 1)]
    return {**out, "ok": True, "route": P, "legs": len(P) - 1, "turn_points": len(P) - 2, "leg_lengths_m": ll,
            "long_legs": [k + 1 for k, v in enumerate(ll) if max_leg_soft and v > max_leg_soft + 1e-6],
            "length_m": round(float(sum(np.linalg.norm(np.diff(np.array(P), axis=0), axis=1))), 3),
            "tightest": tightest_point(P[1:-1] + [P[0], P[-1]], [[P[k], P[k + 1]] for k in range(len(P) - 1)], sigma, margin)}


def tightest_point(points, legs, sigma, margin=0.10):
    """Clearance numbers from the 2D map (distance to the nearest occupied/unknown cell) at turn points (need 0.5 + sigma + margin)
    and along legs (need 0.3 + sigma + margin). Returns the smallest slack with where it is."""
    from crossbot.robots.g1 import carry_route as CR
    M0 = CR.load_map(0.0)
    import cv2
    dt = cv2.distanceTransform(M0["free"].astype(np.uint8), cv2.DIST_L2, 5) * M0["res"]

    def clr(q):
        r, c = CR._cell(M0, q)
        return float(dt[r, c]) if 0 <= r < dt.shape[0] and 0 <= c < dt.shape[1] else 0.0
    best = None
    for q in points:
        s = clr(q) - (0.50 + sigma + margin)
        if best is None or s < best["slack_m"]:
            best = {"where": "turn/stop point", "xy": [round(float(q[0]), 3), round(float(q[1]), 3)], "clearance_m": round(clr(q), 3), "need_m": round(0.50 + sigma + margin, 3), "slack_m": round(s, 3)}
    for a, b in legs:
        a, b = np.asarray(a, float), np.asarray(b, float)
        for s_ in np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 0.025))):
            q = a + (b - a) * s_; s = clr(q) - (0.30 + sigma + margin)
            if best is None or s < best["slack_m"]:
                best = {"where": "straight leg", "xy": [round(float(q[0]), 3), round(float(q[1]), 3)], "clearance_m": round(clr(q), 3), "need_m": round(0.30 + sigma + margin, 3), "slack_m": round(s, 3)}
    return best



def straight_to_stop_free(xy, heading_deg, sigma, margin=0.10, max_d=1.0, step=0.05):
    """When the robot stands where the stop disk is not free (e.g. after a lidar fix moved the estimate), the nearest point straight
    ahead or behind (no turning) that is free at the stop-disk inflation, with the straight segment free at the passing inflation."""
    from crossbot.robots.g1 import carry_route as CR
    Mp, Ms = CR.load_map(0.30 + sigma + margin), CR.load_map(0.50 + sigma + margin)

    def free(M, q):
        r, c = CR._cell(M, q)
        return 0 <= r < M["free"].shape[0] and 0 <= c < M["free"].shape[1] and bool(M["free"][r, c])
    h = np.array([math.cos(math.radians(heading_deg)), math.sin(math.radians(heading_deg))]); p0 = np.asarray(xy, float)
    for dd in np.arange(step, max_d + 1e-9, step):
        for sgn in (1.0, -1.0):
            q = p0 + sgn * dd * h
            if free(Ms, q) and all(free(Mp, p0 + sgn * s * h) for s in np.arange(0.0, dd + 1e-9, 0.025)):
                return {"xy": [round(float(q[0]), 3), round(float(q[1]), 3)], "d_m": round(float(sgn * dd), 3)}
    return None



# ---------------------------------------------------------------- carrying (Dhruv 04:15 carryingTray; coordinator 17:4x)
_DT_CACHE = {}


def _layer_occupancy(M0):
    """Occupied cells of the low and high layered prior maps resampled onto the 2D map grid (same 5 cm grid and origin here)."""
    import cv2, yaml
    from pathlib import Path
    md = Path(__file__).resolve().parents[3] / "envs" / "coffee_lab" / "maps"; occ = np.zeros_like(M0["free"], bool)
    H, W = occ.shape; res = M0["res"]; ox, oy = M0["origin"][:2]
    for nm in ("coffee_lab_layer_low", "coffee_lab_layer_high"):
        meta = yaml.safe_load((md / f"{nm}.yaml").read_text()); img = cv2.imread(str(md / meta["image"]), cv2.IMREAD_GRAYSCALE) < 50
        r2, ox2, oy2 = meta["resolution"], meta["origin"][0], meta["origin"][1]; H2 = img.shape[0]
        v, u = np.nonzero(img); x = ox2 + (u + 0.5) * r2; y = oy2 + (H2 - 1 - v + 0.5) * r2
        cu = ((x - ox) / res).astype(int); cv_ = (H - 1 - ((y - oy) / res)).astype(int)
        ok = (cu >= 0) & (cu < W) & (cv_ >= 0) & (cv_ < H); occ[cv_[ok], cu[ok]] = True
    return occ


def _dt_map(exclude_box=None, margin=0.08):
    """Distance-to-obstacle map; exclude_box (x0, x1, y0, y1) removes the target surface's cells (+margin) first."""
    key = None if exclude_box is None else tuple(round(float(v), 3) for v in exclude_box)
    if key in _DT_CACHE:
        return _DT_CACHE[key]
    from crossbot.robots.g1 import carry_route as CR
    import cv2
    M0 = CR.load_map(0.0); fr = M0["free"].copy()
    fr &= ~_layer_occupancy(M0)          # union with the height-layered maps: the live check also sees low/high-layer obstacles
    if exclude_box is not None:
        H = fr.shape[0]; res = M0["res"]; ox, oy = M0["origin"]
        c0, c1 = int((exclude_box[0] - margin - ox) / res), int(math.ceil((exclude_box[1] + margin - ox) / res))
        r0, r1 = H - 1 - int(math.ceil((exclude_box[3] + margin - oy) / res)), H - 1 - int((exclude_box[2] - margin - oy) / res)
        fr[max(r0, 0):r1 + 1, max(c0, 0):c1 + 1] = True
    out = (dict(M0, free=fr), cv2.distanceTransform(fr.astype(np.uint8), cv2.DIST_L2, 5) * M0["res"])
    _DT_CACHE[key] = out
    return out


def _clr(M0, dt, q):
    from crossbot.robots.g1 import carry_route as CR
    r, c = CR._cell(M0, q)
    return float(dt[r, c]) if 0 <= r < dt.shape[0] and 0 <= c < dt.shape[1] else 0.0


def footprint_clearance_map(M0, dt, x, y, yaw, foot, step=0.02):
    """Map clearance of the footprint edge: min distance-to-obstacle over points on the footprint boundary (and 0 if any interior
    sample is inside an obstacle). exclude_box (x0, x1, y0, y1): the target surface, exempt on the final approach."""
    ca, sa = math.cos(yaw), math.sin(yaw); F = np.asarray(foot, float); best = np.inf
    pts = []
    for i in range(len(F)):
        a, b = F[i], F[(i + 1) % len(F)]; n = max(2, int(np.linalg.norm(b - a) / step))
        pts += [a + (b - a) * s for s in np.linspace(0, 1, n, endpoint=False)]
    pts += [np.array([fx, fy]) for fx in np.linspace(F[:, 0].min(), F[:, 0].max(), 6) for fy in np.linspace(F[:, 1].min(), F[:, 1].max(), 4)]
    for q in pts:
        best = min(best, _clr(M0, dt, (x + ca * q[0] - sa * q[1], y + sa * q[0] + ca * q[1])))
    return best


def carry_route(start, start_heading_deg, goal, sigma, foot, r_sw, need=0.14, node_step=0.25, max_leg=2.5, max_leg_soft=1.2,
                gap_penalty=5.0, long_penalty=3.0, turn_cost=0.3, withdraw_max=1.6, exclude_start_box=None, cell_margin=0.05):
    """Straight legs whose swept carrying footprint (heading = leg direction, walking forward) keeps >= need (0.10 m + live
    noise) from map obstacles; heading changes only at points whose map clearance >= r_sw + need (the tray's swept circle);
    the first leg may be a straight withdraw at the start heading (backwards, target surface exempt) to a turn point. Global
    sigma only prefers wider gaps (cost), it never forbids a gap: live sensing governs the squeeze (carryingTray)."""
    import heapq
    M0, dt = _dt_map()
    turn_need = r_sw + need + cell_margin      # map cells (5 cm) can sit up to a cell inside real surfaces: the live check must still pass

    M0x, dtx = _dt_map(exclude_start_box) if exclude_start_box is not None else (M0, dt)

    def leg_clear(a, b, yaw, excl=None):
        Mm, dd_ = (M0x, dtx) if excl is not None else (M0, dt)
        L = float(np.linalg.norm(b - a)); n = max(2, int(L / 0.05))
        return min(footprint_clearance_map(Mm, dd_, *(a + (b - a) * s), yaw, foot) for s in np.linspace(0, 1, n))
    H, W = dt.shape
    xs = np.arange(M0["origin"][0], M0["origin"][0] + W * M0["res"], node_step); ys = np.arange(M0["origin"][1], M0["origin"][1] + H * M0["res"], node_step)
    cand = [(float(x), float(y)) for x in xs for y in ys if _clr(M0, dt, (x, y)) >= turn_need]
    s0, g0 = np.asarray(start, float), np.asarray(goal, float)
    out = {"need_m": need, "turn_need_m": round(turn_need, 3), "sigma_m": round(float(sigma), 3)}
    if _clr(M0, dt, g0) < turn_need:
        return {**out, "ok": False, "reason": "no route under the carry rule", "why": f"pre-stance swept circle {(_clr(M0, dt, g0)):.3f} m < {turn_need:.3f}"}
    h0 = math.radians(start_heading_deg); u0 = np.array([math.cos(h0), math.sin(h0)])
    wd = [tuple(s0 + sg_ * dd_ * u0) for dd_ in np.arange(0.10, withdraw_max + 1e-9, 0.05) for sg_ in (-1.0, 1.0)
          if _clr(M0, dt, s0 + sg_ * dd_ * u0) >= turn_need]
    N = [tuple(s0), tuple(g0)] + wd + cand; N = np.array(N)
    # start: withdraw straight along -heading to a turn point (or a direct straight leg at the start heading)
    dist, prev, info, pq, done = {0: 0.0}, {}, {}, [], set()
    for j in range(1, len(N)):
        v = N[j] - s0; L = float(np.linalg.norm(v))
        if L < 1e-6 or L > withdraw_max:
            continue
        c = leg_clear(s0, N[j], h0, exclude_start_box)      # heading held at the start heading (holonomic step, no turn)
        if c >= need:
            dist[j] = L + turn_cost; prev[j] = 0; info[j] = {"mode": "withdraw (heading held)", "heading": start_heading_deg, "clearance_m": round(c, 3)}
            heapq.heappush(pq, (dist[j], j))
    done.add(0)
    while pq:
        d0, i = heapq.heappop(pq)
        if i in done:
            continue
        done.add(i)
        if i == 1:
            break
        dd = np.linalg.norm(N - N[i], axis=1)
        for j in np.where((dd < max_leg) & (dd > 1e-6))[0]:
            j = int(j)
            if j in done or j == 0:
                continue
            yaw = math.atan2(N[j][1] - N[i][1], N[j][0] - N[i][0])
            base = d0 + dd[j] + turn_cost + long_penalty * max(0.0, dd[j] - max_leg_soft)
            if base >= dist.get(j, 1e18):
                continue
            c = leg_clear(N[i], N[j], yaw)
            if c < need:
                continue
            nd = base + gap_penalty * max(0.0, need + sigma - c)
            if nd < dist.get(j, 1e18):
                dist[j] = nd; prev[j] = i; info[j] = {"mode": "forward", "heading": round(math.degrees(yaw), 2), "clearance_m": round(c, 3)}; heapq.heappush(pq, (nd, j))
    if 1 not in prev:
        return {**out, "ok": False, "reason": "no route under the carry rule", "why": f"no chain of legs ({len(cand)} turn points)"}
    path = [1]
    while path[-1] != 0:
        path.append(prev[path[-1]])
    path = path[::-1]
    legs = [{"from": [round(float(v), 3) for v in N[path[k]]], "to": [round(float(v), 3) for v in N[path[k + 1]]], **info[path[k + 1]],
             "length_m": round(float(np.linalg.norm(N[path[k + 1]] - N[path[k]])), 3),
             "turn_point_clearance_m": round(_clr(M0, dt, N[path[k + 1]]), 3)} for k in range(len(path) - 1)]
    return {**out, "ok": True, "legs": legs, "route": [legs[0]["from"]] + [L["to"] for L in legs],
            "min_leg_clearance_m": min(L["clearance_m"] for L in legs), "leg_lengths_m": [L["length_m"] for L in legs]}


def carry_pre_stance(cand, r_sw, need=0.14, d_min=0.55, d_max=2.2, step=0.05):
    """Nearest point on the stance's outward normal where the tray's swept circle clears map obstacles by need (turn point)."""
    M0, dt = _dt_map(); n = np.asarray(cand["normal"]); e = np.asarray(cand["edge_point"])
    for dd in np.arange(d_min, d_max + 1e-9, step):
        q = e + n * dd
        if _clr(M0, dt, q) >= r_sw + need:
            return {"pre": [round(float(q[0]), 3), round(float(q[1]), 3)], "pre_d": round(float(dd), 3)}
    return None


def lateral_correction(B, foot, near=0.35, k=0.5, vmax=0.05):
    """Corridor centring from live body-frame points (x forward, y left): footprint-edge clearance on the left and right
    alongside the footprint; returns (vy, left_m, right_m). vy = 0 unless one side is within `near`."""
    F = np.asarray(foot, float); x0, x1 = F[:, 0].min() - 0.05, F[:, 0].max() + 0.05; yl, yr = F[:, 1].max(), -F[:, 1].min()
    if B is None or len(B) == 0:
        return 0.0, None, None
    m = (B[:, 0] >= x0) & (B[:, 0] <= x1)
    L = B[m & (B[:, 1] > yl), 1] - yl; R = -B[m & (B[:, 1] < -yr), 1] - yr
    l_ = float(L.min()) if len(L) else None; r_ = float(R.min()) if len(R) else None
    if l_ is None or r_ is None:
        side = l_ if l_ is not None else r_
        if side is None or side >= near:
            return 0.0, l_, r_
        vy = -k * (near - side) if l_ is not None else k * (near - side)
    elif min(l_, r_) >= near:
        return 0.0, l_, r_
    else:
        vy = k * (l_ - r_) / 2.0
    return float(np.clip(vy, -vmax, vmax)), l_, r_



def split_legs(legs, max_len=1.2):
    """Split legs longer than max_len into equal collinear sub-legs (stops for a lidar fix, no heading change)."""
    out = []
    for L in legs:
        a, b = np.asarray(L["from"], float), np.asarray(L["to"], float); n = int(math.ceil(L["length_m"] / max_len - 1e-9)) if L["length_m"] > max_len else 1
        for k in range(n):
            p0, p1 = a + (b - a) * k / n, a + (b - a) * (k + 1) / n
            out.append({**L, "from": [round(float(v), 3) for v in p0], "to": [round(float(v), 3) for v in p1], "length_m": round(float(np.linalg.norm(p1 - p0)), 3),
                        "stop_only": k < n - 1})
    return out



def prior_points(around_xy, radius=3.5):
    """Occupied cells of the height-layered prior maps (low + high) within radius: furniture prior for the stance check."""
    import cv2, yaml
    from pathlib import Path
    md = Path(__file__).resolve().parents[3] / "envs" / "coffee_lab" / "maps"
    out = []
    for nm in ("coffee_lab_layer_low", "coffee_lab_layer_high"):
        meta = yaml.safe_load((md / f"{nm}.yaml").read_text()); img = cv2.imread(str(md / meta["image"]), cv2.IMREAD_GRAYSCALE)
        occ = img < 50; v, u = np.nonzero(occ); res = meta["resolution"]; ox, oy = meta["origin"][:2]; H = img.shape[0]
        x = ox + (u + 0.5) * res; y = oy + (H - 1 - v + 0.5) * res
        m = np.hypot(x - around_xy[0], y - around_xy[1]) < radius
        out.append(np.c_[x[m], y[m]])
    return np.vstack(out) if out else np.zeros((0, 2))



def split_legs_gap(legs, foot, max_len=1.2, gap_thresh=0.25, lead=0.30):
    """Carry legs: a leg section whose map footprint clearance is below gap_thresh is a GAP (coordinator 18:0x): no stops inside
    it; stops are placed `lead` before its entry and after its exit; elsewhere stops at most max_len apart. Each gap carries the
    distance from its centre to the nearest alternative passage (for sigma < half that distance)."""
    M0, dt = _dt_map()
    out = []
    for L in legs:
        a, b = np.asarray(L["from"], float), np.asarray(L["to"], float); Ln = float(np.linalg.norm(b - a)); yaw = math.atan2(b[1] - a[1], b[0] - a[0])
        ss = np.arange(0.0, Ln + 1e-9, 0.05); cl = np.array([footprint_clearance_map(M0, dt, *(a + (b - a) * s / max(Ln, 1e-9)), yaw, foot) for s in ss])
        tight = cl < gap_thresh
        if not tight.any() or str(L.get("mode", "")).startswith("withdraw"):
            for sub in split_legs([L], max_len):
                out.append(sub)
            continue
        i0, i1 = int(np.argmax(tight)), int(len(tight) - 1 - np.argmax(tight[::-1]))
        s_in, s_out = max(0.0, ss[i0] - lead), min(Ln, ss[i1] + lead)
        cuts = [0.0]
        if s_in > 1e-6:
            n_ = int(math.ceil(s_in / max_len)); cuts += [s_in * k / n_ for k in range(1, n_ + 1)]
        cuts.append(s_out)
        if Ln - s_out > 1e-6:
            n_ = int(math.ceil((Ln - s_out) / max_len)); cuts += [s_out + (Ln - s_out) * k / n_ for k in range(1, n_ + 1)]
        cuts = sorted(set(round(c, 4) for c in cuts))
        jmin = i0 + int(np.argmin(cl[i0:i1 + 1])); cpt = a + (b - a) * ss[jmin] / Ln
        wrong = alt_gap_distance(M0, dt, cpt, yaw, foot)
        for k in range(len(cuts) - 1):
            p0, p1 = a + (b - a) * cuts[k] / Ln, a + (b - a) * cuts[k + 1] / Ln
            is_gap = cuts[k] <= s_in + 1e-6 and cuts[k + 1] >= s_out - 1e-6
            out.append({**L, "from": [round(float(v), 3) for v in p0], "to": [round(float(v), 3) for v in p1], "length_m": round(float(np.linalg.norm(p1 - p0)), 3),
                        "stop_only": k < len(cuts) - 2, "gap_pass": bool(is_gap),
                        **({"gap": {"min_map_clearance_m": round(float(cl[jmin]), 3), "centre": [round(float(cpt[0]), 3), round(float(cpt[1]), 3)],
                                    "tight_from_to_m": [round(float(ss[i0]), 2), round(float(ss[i1]), 2)], "alt_gap_distance_m": wrong}} if is_gap else {})})
    return out


def alt_gap_distance(M0, dt, centre, yaw, foot, reach=2.5, need=0.14):
    """Distance from this gap's centre to the nearest other passage across the leg (points on the perpendicular line where the
    footprint half-width + need fits), skipping the passage that contains this gap. None if there is none within reach."""
    F = np.asarray(foot, float); half = float(np.abs(F[:, 1]).max()) + need
    n = np.array([-math.sin(yaw), math.cos(yaw)]); c = np.asarray(centre, float)
    offs = np.arange(-reach, reach + 1e-9, 0.02); ok = np.array([_clr(M0, dt, c + o * n) >= half for o in offs])
    # the run containing the centre (offset 0) or the nearest ok sample to 0
    i0 = int(np.argmin(np.abs(offs))); best = None
    if not ok[i0]:
        cand = np.flatnonzero(ok)
        if len(cand) == 0:
            return None
        i0 = int(cand[np.argmin(np.abs(offs[cand]))])
    lo, hi = i0, i0
    while lo > 0 and ok[lo - 1]: lo -= 1
    while hi < len(ok) - 1 and ok[hi + 1]: hi += 1
    for j in list(range(lo - 1, -1, -1)) + list(range(hi + 1, len(ok))):
        if ok[j]:
            d = abs(offs[j]); best = d if best is None or d < best else best
    return None if best is None else round(float(best), 3)


def gap_edges_live(B, foot, ahead=(0.2, 2.0), side=0.9):
    """Live edges of the gap ahead from body-frame points (x forward, y left): nearest point left and right of the footprint
    within the look-ahead band. Returns (left_m, right_m, offset_m) with offset = (left - right) / 2 (move left if > 0)."""
    if B is None or len(B) == 0:
        return None, None, None
    F = np.asarray(foot, float); yl, yr = F[:, 1].max(), -F[:, 1].min()
    m = (B[:, 0] >= ahead[0]) & (B[:, 0] <= ahead[1])
    Lp = B[m & (B[:, 1] > yl) & (B[:, 1] < yl + side), 1] - yl; Rp = -B[m & (B[:, 1] < -yr) & (B[:, 1] > -yr - side), 1] - yr
    l_ = float(Lp.min()) if len(Lp) else None; r_ = float(Rp.min()) if len(Rp) else None
    return l_, r_, (None if l_ is None or r_ is None else (l_ - r_) / 2.0)
