
import os, json, sys, math
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
sys.path.insert(0, ".")
from crossbot.robots.g1 import tray as TR
p = os.path.abspath("envs/coffee_lab/assets/simready/mug_red/dishware_mug_coffee_a01/simready_usd/sm_dishware_mug_coffee_a01_01.usd")
st = Usd.Stage.CreateInMemory(); UsdGeom.Xform.Define(st, "/W"); vp = UsdGeom.Xform.Define(st, "/W/v").GetPrim(); vp.GetReferences().AddReference(p)
mesh = [q for q in Usd.PrimRange(vp, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)) if q.GetName() == "body_01_mesh_00"][0]
approx = mesh.GetAttribute("physics:approximation").Get()
xf = UsdGeom.Xformable(mesh).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
P = np.array([list(xf.Transform(v)) for v in UsdGeom.Mesh(mesh).GetPointsAttr().Get()], float)
TRAY = TR.FLAT_TRAY; MUG, ESP = TR.MUG, TR.ESPRESSO
S = np.array([MUG.radius / 0.0405, MUG.radius / 0.0405, MUG.height / 0.0972]); T = np.array([0, 0, -MUG.height / 2])
CUPS = [(MUG, (0.08, 0.10)), (MUG, (-0.08, 0.10)), (ESP, (0.08, -0.10)), (ESP, (-0.08, -0.10))]
hx, hy, w, H, b = TRAY.depth_x / 2, TRAY.length_y / 2, TRAY.wall, TRAY.height, TRAY.bottom
def spawn(seed):
    rng = np.random.default_rng(1000 + seed)
    yaw0 = float(rng.uniform(-math.radians(3), math.radians(3)))
    out = []
    for spec, (cx, cy) in CUPS:
        jx, jy = rng.uniform(-0.01, 0.01, 2)
        u = float(rng.uniform(-math.pi, math.pi))
        out.append((spec, np.array([cx + jx, cy + jy, b + spec.height / 2 + 0.001]), u))
    return yaw0, out
def mug_pts(c, u):
    R = np.array([[math.cos(u), -math.sin(u), 0], [math.sin(u), math.cos(u), 0], [0, 0, 1]])
    return (P * S + T) @ R.T + c
def hull2d(Q):
    pts = sorted(set(map(tuple, np.round(Q[:, :2], 6))))
    def cr(o, a, b_): return (a[0]-o[0])*(b_[1]-o[1]) - (a[1]-o[1])*(b_[0]-o[0])
    lo, up = [], []
    for q in pts:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], q) <= 0: lo.pop()
        lo.append(q)
    for q in reversed(pts):
        while len(up) >= 2 and cr(up[-2], up[-1], q) <= 0: up.pop()
        up.append(q)
    return np.array(lo[:-1] + up[:-1])
def in_hull(h, q):
    n = len(h); s = []
    for i in range(n):
        a, c = h[i], h[(i + 1) % n]
        s.append((c[0]-a[0])*(q[1]-a[1]) - (c[1]-a[1])*(q[0]-a[0]))
    return np.all(np.array(s) >= 0, axis=0)
def evaluate(seed):
    yaw0, cups = spawn(seed); res = {"seed": seed, "pen_mm": {}, "handle_dir_deg": []}
    bodies = []
    for spec, c, u in cups:
        if spec is MUG:
            Q = mug_pts(c, u); bodies.append(("mug", Q, c, spec)); res["handle_dir_deg"].append(round(math.degrees(u + math.pi) % 360, 1))
        else:
            bodies.append(("esp", None, c, spec))
    worst = 0.0
    for i, (kind, Q, c, spec) in enumerate(bodies):
        if Q is None: continue
        low = Q[Q[:, 2] <= H]              # below the wall top
        # walls: inner faces x = +-(hx - w), y = +-(hy - w); penetration = how far beyond the inner face
        pen_w = max(0.0, (np.abs(low[:, 0]) - (hx - w)).max(), (np.abs(low[:, 1]) - (hy - w)).max()) if len(low) else 0.0
        res["pen_mm"][f"cup{i}_wall"] = round(1000 * pen_w, 2); worst = max(worst, pen_w)
        for j, (k2, Q2, c2, s2) in enumerate(bodies):
            if j == i: continue
            if Q2 is None:   # espresso cylinder proxy
                d = np.linalg.norm(Q[:, :2] - c2[:2], axis=1); zin = (Q[:, 2] >= c2[2] - s2.height / 2) & (Q[:, 2] <= c2[2] + s2.height / 2)
                pen = max(0.0, float((s2.radius - d[zin]).max())) if zin.any() else 0.0
            else:            # other mug's convex hull (2D, z overlaps since same heights)
                h2 = hull2d(Q2); inside = in_hull(h2, Q[:, :2].T)
                if inside.any():
                    # depth: distance from inside points to hull boundary (min over edges), max over points
                    dd = []
                    for q in Q[inside][:, :2]:
                        e = [abs((h2[(k + 1) % len(h2)][0]-h2[k][0])*(q[1]-h2[k][1]) - (h2[(k + 1) % len(h2)][1]-h2[k][1])*(q[0]-h2[k][0])) / np.linalg.norm(h2[(k + 1) % len(h2)]-h2[k]) for k in range(len(h2))]
                        dd.append(min(e))
                    pen = max(dd)
                else:
                    pen = 0.0
            if pen > 0:
                res["pen_mm"][f"cup{i}_vs_cup{j}"] = round(1000 * pen, 2); worst = max(worst, pen)
    res["worst_pen_mm"] = round(1000 * worst, 2)
    return res
seeds = list(range(0, 60))
rows = [evaluate(s) for s in seeds]
out = {"mug_collider": {"prim": str(mesh.GetPath()), "approximation": approx, "n_points": len(P), "asset_bounds_m": [P.min(0).tolist(), P.max(0).tolist()]}, "rows": rows}
json.dump(out, open("/tmp/g1_spawn_overlap.json", "w"), indent=1)
print("approx", approx, len(P))
for r_ in rows:
    if r_["worst_pen_mm"] > 0 or r_["seed"] in (8, 20):
        print(r_["seed"], r_["worst_pen_mm"], r_["pen_mm"], r_["handle_dir_deg"])
print("seeds with any penetration:", [r_["seed"] for r_ in rows if r_["worst_pen_mm"] > 0])
