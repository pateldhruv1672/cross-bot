#!/usr/bin/env python3
"""SimReady Central alternative-cup audit (read-only geometry/physics measurement of pinned catalogue USDs).

Measures what PhysX would collide with: the union of the asset's own collision prims (convexHull prims as their convex
hulls, sdf/triangle prims as the mesh itself). Reports open-interior checks, outer/inner profile, fit against the D00154
coffee station (planner constants passed in, never tuned here), and for --fill a quasi-static liquid payload (no fluid
simulation) combined with the asset's AUTHORED rigid-body mass/COM/inertia. No physics is simulated by this tool.

usage: simready_cup_audit.py <root.usd> [--fill] [--headspace 0.010] [--density 1000]
"""
import argparse, json, math
import numpy as np, trimesh
from pxr import Usd, UsdGeom, UsdPhysics, Gf

def _tri(pr, xc, mpu):
    m = UsdGeom.Mesh(pr); P = np.array(m.GetPointsAttr().Get(), float)
    fc = np.array(m.GetFaceVertexCountsAttr().Get()); fi = np.array(m.GetFaceVertexIndicesAttr().Get())
    M = np.array(xc.GetLocalToWorldTransform(pr)); P = (np.c_[P, np.ones(len(P))] @ M)[:, :3] * mpu
    F = []; k = 0
    for c in fc:
        for t in range(1, c - 1): F.append([fi[k], fi[k + t], fi[k + t + 1]])
        k += c
    return trimesh.Trimesh(P, np.array(F), process=False)

def load(path):
    st = Usd.Stage.Open(path); dp = st.GetDefaultPrim()
    if dp and dp.GetVariantSets().HasVariantSet("PhysX"): dp.GetVariantSets().GetVariantSet("PhysX").SetVariantSelection("Enabled")
    xc = UsdGeom.XformCache(); mpu = UsdGeom.GetStageMetersPerUnit(st)
    cols, approx, body = [], set(), {}
    for pr in Usd.PrimRange(st.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if pr.HasAPI(UsdPhysics.RigidBodyAPI) or pr.HasAPI(UsdPhysics.MassAPI):
            for n in ("physics:mass", "physics:centerOfMass", "physics:diagonalInertia", "physics:principalAxes", "physics:density"):
                a = pr.GetAttribute(n)
                if a and a.HasAuthoredValue():
                    v = a.Get(); body.setdefault(n, v if isinstance(v, float) else list(v.GetImaginary()) + [v.GetReal()] if isinstance(v, Gf.Quatf) else list(v))
        if pr.IsA(UsdGeom.Mesh) and pr.HasAPI(UsdPhysics.CollisionAPI):
            ap = pr.GetAttribute("physics:approximation").Get(); approx.add(str(ap)); t = _tri(pr, xc, mpu)
            cols.append(t.convex_hull if ap == "convexHull" else t)
    return trimesh.util.concatenate(cols), sorted(approx), len(cols), body, mpu, UsdGeom.GetStageUpAxis(st)

def profile(C, n=160):
    lo, hi = C.bounds; z0, z1 = lo[2], hi[2]
    top = C.vertices[C.vertices[:, 2] > z1 - 0.03 * (z1 - z0)]; c = (top[:, :2].min(0) + top[:, :2].max(0)) / 2
    R = trimesh.ray.ray_triangle.RayMeshIntersector(C); ang = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    d = np.c_[np.cos(ang), np.sin(ang), 0 * ang]
    def inner(z):
        l, _, _ = R.intersects_location(np.tile([c[0], c[1], z], (36, 1)), d, multiple_hits=False)
        return float(np.min(np.linalg.norm(l[:, :2] - c, axis=1))) if len(l) else float("nan")
    def outer(z):
        o = np.c_[c[0] + 0.3 * np.cos(ang), c[1] + 0.3 * np.sin(ang), np.full(36, z)]
        l, _, _ = R.intersects_location(o, -d, multiple_hits=False)
        return float(np.max(np.linalg.norm(l[:, :2] - c, axis=1))) if len(l) else float("nan")
    la, _, _ = R.intersects_location(np.array([[c[0], c[1], z1 + 0.05]]), np.array([[0, 0, -1]]), multiple_hits=False)
    floor = float(la[0][2]) if len(la) else float("nan")
    zs = np.linspace(floor + 0.0005, z1 - 0.0005, n)
    return dict(z0=float(z0), z1=float(z1), axis=c, floor=floor, zs=zs, ri=np.array([inner(z) for z in zs]),
                ro=np.array([outer(z) for z in zs]), inner=inner, outer=outer)

def liquid(pf, level, rho):
    zs, ri = pf["zs"], pf["ri"]; dz = zs[1] - zs[0]; m = (zs <= level) & np.isfinite(ri)
    if not m.any(): return 0.0, np.zeros(3), np.zeros((3, 3)), 0.0
    a = np.pi * ri[m] ** 2 * dz; V = float(a.sum()); M = V * rho; zc = float((a * zs[m]).sum() / V)
    Izz = float((0.5 * a * rho * ri[m] ** 2).sum()); Ixx = float((a * rho * (0.25 * ri[m] ** 2 + (zs[m] - zc) ** 2)).sum())
    return M, np.array([pf["axis"][0], pf["axis"][1], zc]), np.diag([Ixx, Ixx, Izz]), V

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("usd"); ap.add_argument("--fill", action="store_true")
    ap.add_argument("--headspace", type=float, default=0.010); ap.add_argument("--density", type=float, default=1000.0)
    ap.add_argument("--tcp-frac", type=float, default=0.75); ap.add_argument("--tcp-min", type=float, default=0.066)
    ap.add_argument("--finger-half", type=float, default=0.017); ap.add_argument("--gripper-open", type=float, default=0.084)
    a = ap.parse_args()
    C, approx, ncol, body, mpu, up = load(a.usd); pf = profile(C)
    z0, z1 = pf["z0"], pf["z1"]; H = z1 - z0; tcp = max(a.tcp_frac * H, a.tcp_min); band = (tcp - a.finger_half, tcp + a.finger_half)
    zb = np.linspace(band[0], min(band[1], H - 0.001), 8)
    out = {"usd": a.usd, "metersPerUnit": mpu, "upAxis": up, "collider_approximations": approx, "n_collision_prims": ncol,
           "authored_body": body, "height_m": H, "base_z_m": z0, "floor_above_base_m": pf["floor"] - z0,
           "open_top": bool(np.isfinite(pf["floor"]) and pf["floor"] - z0 < 0.25 * H),
           "rim_outer_d_m": 2 * pf["outer"](z1 - 0.001), "rim_inner_d_m": 2 * pf["inner"](z1 - 0.002),
           "base_outer_d_m": 2 * pf["outer"](z0 + 0.002), "max_outer_d_m": 2 * float(np.nanmax(pf["ro"])),
           "side_grasp": {"tcp_above_base_m": tcp, "finger_band_m": list(band), "finger_top_above_rim_m": max(0.0, band[1] - H),
                          "width_at_tcp_m": 2 * pf["outer"](z0 + tcp), "max_width_in_band_m": 2 * max(pf["outer"](z0 + z) for z in zb),
                          "clearance_per_side_open_m": (a.gripper_open - 2 * max(pf["outer"](z0 + z) for z in zb)) / 2},
           "profile_mm": [[round((z - z0) * 1e3, 2), round(r * 1e3, 2), round(o * 1e3, 2)] for z, r, o in zip(pf["zs"][::8], pf["ri"][::8], pf["ro"][::8])]}
    dz = pf["zs"][1] - pf["zs"][0]; ok = np.isfinite(pf["ri"])
    out["brim_volume_ml"] = float((np.pi * pf["ri"][ok] ** 2).sum() * dz * 1e6)
    if a.fill and "physics:mass" in body:
        ms = float(body["physics:mass"]); cs = np.array(body.get("physics:centerOfMass", [0, 0, 0]), float)
        q = body.get("physics:principalAxes", [0, 0, 0, 1]); Rq = trimesh.transformations.quaternion_matrix([q[3], q[0], q[1], q[2]])[:3, :3]
        Is = Rq @ np.diag(body.get("physics:diagonalInertia", [0, 0, 0])) @ Rq.T
        full_level = z1 - a.headspace; _, _, _, Vfull = liquid(pf, full_level, a.density)
        fills = {}
        for name, frac in (("empty", 0.0), ("half", 0.5), ("full", 1.0)):
            if frac == 0: lvl = None; Ml, cl, Il, V = 0.0, np.zeros(3), np.zeros((3, 3)), 0.0
            elif frac == 1.0: lvl = full_level; Ml, cl, Il, V = liquid(pf, lvl, a.density)
            else:  # half: bisection on level; volume quantised by the slice step (~1.6 ml for D00512)
                lo_, hi_ = pf["floor"], full_level
                for _ in range(50):
                    mid = (lo_ + hi_) / 2; _, _, _, V = liquid(pf, mid, a.density)
                    lo_, hi_ = (mid, hi_) if V < frac * Vfull else (lo_, mid)
                lvl = (lo_ + hi_) / 2; Ml, cl, Il, V = liquid(pf, lvl, a.density)
            M = ms + Ml; com = (ms * cs + Ml * cl) / M
            def shift(I, m, c): d = c - com; return I + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
            I = shift(Is, ms, cs) + (shift(Il, Ml, cl) if Ml else 0)
            ev, evec = np.linalg.eigh(I)
            if np.linalg.det(evec) < 0: evec[:, 2] *= -1
            qa = trimesh.transformations.quaternion_from_matrix(np.vstack([np.hstack([evec, [[0], [0], [0]]]), [0, 0, 0, 1]]))  # wxyz
            fills[name] = {"inertia_about_com": I.tolist(), "principal_axes_wxyz": [float(v) for v in qa],"fillFraction": frac, "volume_ml": V * 1e6, "level_z_m": lvl, "headspace_below_brim_m": (z1 - lvl) if lvl else None,
                           "payload_mass_kg": M, "payload_com_m": com.tolist(), "principal_inertia": ev.tolist()}
        out["fill_variants"] = fills; out["usable_full_volume_ml"] = Vfull * 1e6
    print(json.dumps(out, indent=1, default=float))

if __name__ == "__main__":
    main()
