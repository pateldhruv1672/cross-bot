"""Derive an OPEN cup, a SEPARATE lid and empty/half/full fill variants from the pinned PalatialSim D00864 package.

The pinned package (PalatialSim/palatial-nv-asset-library @ 69a87329036cec0440403351c12230970c4e67d8, D00864 "To Go Cup",
CC-BY-4.0, Palatial Platforms) is ONE scanned rigid body: the outer surface of a paper cup with its sleeve and its
lid in place, and 146 convex-hull colliders of that closed solid. It has no interior surface and the lid is not a
separate part. This tool never modifies the package (checksums are verified against the manifest); it writes derived
files next to it:

  D00864_derived/D00864_cup_open.usd   cup body rigid body: the scanned outer surface below the lid (original UVs and
                                       the pinned material by reference), a synthesized inner wall + floor, an OPEN
                                       container collider (wall slabs + floor), variantSet "fill" = empty|half|full
                                       (visual-only coffee body + quasi-static payload mass/COM/inertia)
  D00864_derived/D00864_lid.usd        lid rigid body: the scanned lid surface, a synthesized underside, colliders
                                       = flange slabs (measured inner/outer radii) + top cap hull
  D00864_derived/D00864_assembly_check.usda  cup + lid in the scanned (seated) pose, for render checks only
  D00864_derived/derived_report.json   every measured / assumed number, sha256 of inputs and outputs

    python tools/assets/d00864_derive.py --pkg <dir containing D00864/ and D00864-manifest.json> [--scale 0.75]

Scaled variants (--scale s, cup-size-variants 2026-11-12): the scanned surface is scaled UNIFORMLY by s about the cup base
centre (frame origin) BEFORE measuring, and every measurement landmark/window below is scaled with it, so all reported
geometry is re-measured on the scaled surface (nothing is copied from 1.00x). Rules (stated, applied consistently):
  * scanned thicknesses (sleeve, rim bead, lid flange) scale with s (they are part of the scanned surface);
  * the ASSUMED paper wall T_WALL stays physical (0.4 mm) and the flange collider slab floor stays 0.6 mm;
  * full-fill headspace scales: s * 10 mm (keeps the quasi-static brim spill-proxy angle atan(headspace / r_brim) ~invariant);
  * shell mass: the 1.00x areal density (package 20 g over the 1.00x cup+lid shell area) times the SCALED area (~s^2);
  * liquid: measured scaled interior volume (~s^3) at 1000 kg/m3, quasi-static payload as before.
Output: <pkg>/D00864_derived_s<100*s> (1.00x keeps D00864_derived, untouched).

Pure pxr + numpy (Isaac's python.bat, usd-core or the Spark USD build).
"""
import argparse, hashlib, json, math, sys
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Sdf, Gf, Vt

REPO = "PalatialSim/palatial-nv-asset-library"; REVISION = "69a87329036cec0440403351c12230970c4e67d8"; ASSET = "D00864"
# ---- assumptions (explicit; everything else below is measured from the scan) -------------------------------------
T_WALL = 0.0004            # paperboard wall thickness (single-wall hot cup board ~0.35-0.45 mm); interior is not scanned
HEADSPACE = 0.010          # "full" = brim (top of the rolled rim bead) minus 10 mm, a serving fill line; not brim-full
RHO_LIQUID = 1000.0        # kg/m3, brewed coffee ~ water at serving temperature (0.99-1.00 g/ml)
LID_SPLIT = {"z_top": 0.10035, "r_flange": 0.0380, "z_flange": 0.0930}   # scan partition (see measure())
N_SEG = 32                 # wall / flange slabs around the axis
MAX_DEPEN_VEL = None       # lid maxDepenetrationVelocity (m/s); None = no PhysX override. Round 4 fixtures (spawned lid fit /
                           # lateral retention, docs section 7): no PhysX API (round-3 physics) 5/5 + no dislodge to 2 N;
                           # all APIs + 0.1 m/s cap 0/5 (lids embedded 3.8-6 mm); no offsets + 0.1: 0/5; no cap + 32/4
                           # iterations 2/5; cap 1.0 only: 4/5 but dislodged at 0.2 N. The thin-slab colliders rely on
                           # depenetration, so the cap weakens the flange/bead contact: not used.
LIQUID_MODEL = ("quasi-static rigid payload: the coffee is a visual body plus mass/COM/inertia added to the cup rigid "
                "body; no fluid simulation, no sloshing, no spilling. Tilt and headspace are only a spill PROXY.")


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tri_slice(V, T, z):
    a = V[T]; zz = a[:, :, 2]; s = (zz.min(1) < z) & (zz.max(1) > z); out = []
    for tri in a[s]:
        for i in range(3):
            A, B = tri[i], tri[(i + 1) % 3]
            if (A[2] - z) * (B[2] - z) < 0:
                t = (z - A[2]) / (B[2] - A[2]); out.append(A + t * (B - A))
    return np.array(out)


def measure(V, T, c, s=1.0):
    """Profile of the scanned surface (radii about the vertical axis through c). s: the surface was scaled by s about the
    base centre; every landmark/window is scaled with it (1.00x numbers unchanged for s = 1)."""
    def rings(z):
        P = tri_slice(V, T, z); return np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) if len(P) else np.zeros(0)
    med = lambda z, lim=0.0375 * s: float(np.median(rings(z)[rings(z) < lim]))
    rfl = LID_SPLIT["r_flange"] * s
    # paper cone: unsleeved bands below and above the sleeve
    zz = np.r_[np.arange(0.0105, 0.0250, 0.001), np.arange(0.0790, 0.0965, 0.001)] * s
    rr = np.array([med(z) for z in zz]); A = np.c_[zz, np.ones_like(zz)]
    k, b = np.linalg.lstsq(A, rr, rcond=None)[0]; res = rr - A @ [k, b]
    zs_ = np.arange(0.027, 0.076, 0.002) * s
    sl = np.array([med(z) for z in zs_]) - (k * zs_ + b)
    base = np.array([np.median(rings(z)) for z in np.arange(0.0005, 0.009, 0.001) * s])
    bead = np.array([np.percentile(rings(z)[rings(z) < rfl], 95) for z in np.arange(0.0978, 0.1000, 0.0004) * s])
    fl_in = {round(z * 1000, 2): float(np.percentile(rings(z)[rings(z) > rfl], 2)) for z in np.arange(0.0935, 0.1003, 0.0005) * s}
    fl_out = {round(z * 1000, 2): float(np.percentile(rings(z)[rings(z) > rfl], 99)) for z in np.arange(0.0935, 0.1003, 0.0005) * s}
    axis = V[np.hypot(V[:, 0] - c[0], V[:, 1] - c[1]) < 0.02 * s][:, 2]
    floor_under = float(np.min(axis))
    dome = {round(z * 1000, 2): float(np.percentile(rings(z), 99)) for z in np.arange(0.1015, 0.1110, 0.001) * s}
    return {"cone_k": float(k), "cone_b": float(b), "cone_rms_m": float(np.sqrt(np.mean(res ** 2))), "cone_maxres_m": float(np.abs(res).max()),
            "half_angle_deg": float(math.degrees(math.atan(k))), "sleeve_thickness_m": float(sl.mean()), "sleeve_z_m": [0.0260 * s, 0.0782 * s],
            "base_ring_r_m": [float(base.min()), float(base.max())], "floor_underside_z_m": floor_under,
            "wall_top_z_m": 0.0972 * s, "bead_outer_r_m": float(bead.max()), "brim_z_m": 0.1002 * s,
            "lid_flange_inner_r_m": fl_in, "lid_flange_outer_r_m": fl_out, "lid_flange_bottom_z_m": 0.0933 * s, "lid_ceiling_z_m": 0.1004 * s,
            "lid_top_z_m": float(V[:, 2].max()), "lid_dome_r_m": dome}


def ring_pts(r, z, n, c):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False); return np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(n, z)]


def revolve(prof_z, prof_r, c, n=96, flip=False):
    """Surface of revolution (quads) through (z_i, r_i)."""
    P = np.vstack([ring_pts(r, z, n, c) for z, r in zip(prof_z, prof_r)]); F = []
    for i in range(len(prof_z) - 1):
        for j in range(n):
            a, b_, cc, d = i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j
            F.append([a, d, cc, b_] if flip else [a, b_, cc, d])
    return P, np.array(F)


def disc(r, z, c, n=96, up=True):
    P = np.vstack([[c[0], c[1], z], ring_pts(r, z, n, c)]); F = [[0, 1 + (j + 1) % n, 1 + j] if not up else [0, 1 + j, 1 + (j + 1) % n] for j in range(n)]
    return P, np.array(F)


def annular_slab_pts(r_in0, r_out0, z0, r_in1, r_out1, z1, a0, a1, c):
    pts = []
    for (ri, ro, z) in ((r_in0, r_out0, z0), (r_in1, r_out1, z1)):
        for a in (a0, a1):
            for r in (ri, ro):
                pts.append([c[0] + r * math.cos(a), c[1] + r * math.sin(a), z])
    return np.array(pts)


BOX_F = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]


def shell_props(V, T, mass):
    """Thin-shell (area-weighted) mass properties of a triangle surface: mass, COM, inertia about COM (3x3)."""
    a = V[T]; ar = 0.5 * np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1); w = ar / ar.sum() * mass
    # per triangle: 3 edge-midpoint quadrature (exact for quadratic over a triangle)
    q = np.stack([(a[:, 0] + a[:, 1]) / 2, (a[:, 1] + a[:, 2]) / 2, (a[:, 2] + a[:, 0]) / 2], 1)
    com = (w[:, None, None] * q).sum((0, 1)) / 3 / mass
    d = q - com; I = np.zeros((3, 3))
    for k in range(3):
        dk = d[:, k]; I += np.einsum("t,ti,tj->ij", w / 3, dk, dk) * -1
        I += np.eye(3) * np.einsum("t,ti,ti->", w / 3, dk, dk)
    return float(mass), com, I, float(ar.sum())


def liquid_props(rin, z0, z1, c, rho, n=2000):
    z = np.linspace(z0, z1, n); r = rin(z); dz = np.diff(z); zm = (z[1:] + z[:-1]) / 2; rm = (r[1:] + r[:-1]) / 2
    dm = rho * np.pi * rm ** 2 * dz; m = dm.sum(); zc = (dm * zm).sum() / m
    Izz = (0.5 * dm * rm ** 2).sum(); Ixx = (dm * (rm ** 2 / 4 + (zm - zc) ** 2)).sum()
    return float(m), np.array([c[0], c[1], zc]), np.diag([Ixx, Ixx, Izz]), float(m / rho)


def combine(parts):
    m = sum(p[0] for p in parts); com = sum(p[0] * p[1] for p in parts) / m; I = np.zeros((3, 3))
    for (mi, ci, Ii) in parts:
        d = ci - com; I += Ii + mi * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return m, com, I


def principal(I):
    w, R = np.linalg.eigh(I)
    if np.linalg.det(R) < 0: R[:, 0] *= -1
    # USD matrices are row-vector: the rotation taking principal axes to the body frame has the eigenvectors as rows
    q = Gf.Matrix4d(Gf.Matrix3d(*R.flatten().tolist()).GetTranspose(), Gf.Vec3d(0)).ExtractRotationQuat()
    return w, q


def write_mesh(stage, path, P, F, st=None, st_idx=None, double_sided=False, purpose=None, color=None):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in P]))
    F = [list(f) for f in F]
    m.CreateFaceVertexCountsAttr([len(f) for f in F]); m.CreateFaceVertexIndicesAttr([int(i) for f in F for i in f])
    m.CreateSubdivisionSchemeAttr("none"); m.CreateDoubleSidedAttr(bool(double_sided))
    if st is not None:
        pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        pv.Set(st); pv.SetIndices(Vt.IntArray([int(i) for i in st_idx]))
    if purpose: UsdGeom.Imageable(m).CreatePurposeAttr(purpose)
    if color is not None: m.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    lo, hi = P.min(0), P.max(0); m.CreateExtentAttr([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))])
    return m


def preview_material(stage, path, rgb, rough, metal=0.0, opacity=1.0):
    mat = UsdShade.Material.Define(stage, path); sh = UsdShade.Shader.Define(stage, path + "/Shader"); sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb)); sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal); sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface"); return mat


# usd-core has no PhysxSchema classes: apply the PhysX API schemas by name. Without the applied schema the parser ignores
# the physx* attributes (round-3 finding: maxDepenetrationVelocity, solver iterations, contact offsets and the friction
# combine mode were authored but never applied).
def apply_physx(prim, api_name):
    if api_name not in prim.GetAppliedSchemas():
        prim.AddAppliedSchema(api_name)


def physics_material(stage, path, sf, df, rest):
    mat = UsdShade.Material.Define(stage, path); api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(sf); api.CreateDynamicFrictionAttr(df); api.CreateRestitutionAttr(rest)
    return mat


def collider(stage, path, P, F):
    m = write_mesh(stage, path, P, F, purpose="guide")
    UsdPhysics.CollisionAPI.Apply(m.GetPrim()); UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
    # No explicit contact/rest offset: round-4 check_v3 showed that APPLYING the 2 mm contact offset (authored but ignored
    # in rounds 1-3) lets the falling lid pass the 1.2-1.4 mm bead/flange slabs (spawned fit 0/5, was 5/5 with PhysX's
    # default offsets). The fixture-validated default stays.
    return m


def set_mass(prim, m, com, I):
    w, q = principal(I); api = UsdPhysics.MassAPI.Apply(prim)
    api.CreateMassAttr(float(m)); api.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com)))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, w))); api.CreatePrincipalAxesAttr(Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*map(float, q.GetImaginary()))))
    return w


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pkg", required=True); ap.add_argument("--out", default="")
    ap.add_argument("--scale", type=float, default=1.0, help="uniform scale about the cup base centre (cup and lid together)")
    a = ap.parse_args(); root = Path(a.pkg); s = float(a.scale)
    default = f"{ASSET}_derived" if abs(s - 1.0) < 1e-9 else f"{ASSET}_derived_s{int(round(s * 100)):03d}"
    out = Path(a.out) if a.out else root / default
    rho_a = None
    if abs(s - 1.0) > 1e-9:          # 1.00x areal density (package mass over the 1.00x shell area), measured, not assumed
        ref = build(root, None, 1.0, None, write=False); rho_a = ref["areal_density_kg_m2"]
    r = build(root, out, s, rho_a, write=True)
    print(json.dumps({"out": str(out), "outputs": r["outputs"], "scale": s}, indent=1))


def build(root, out, scale=1.0, rho_a=None, write=True):
    """Derive (write=True) or only measure (write=False) at uniform scale s. rho_a: shell areal density (kg/m2); None =
    keep the package's 20 g total (the 1.00x rule)."""
    root = Path(root); pkg = root / ASSET; sf = float(scale)      # NOT `s`: `s` is the cup stage below
    if write:
        out = Path(out); out.mkdir(parents=True, exist_ok=True)
    man = json.loads((root / f"{ASSET}-manifest.json").read_text())
    assert man["revision"] == REVISION, man["revision"]
    bad = [f["path"] for f in man["files"] if sha(root / f["path"]) != f["sha256"]]
    if bad: sys.exit(f"pinned package checksum mismatch: {bad}")
    usd = pkg / "simready_usd" / f"{ASSET}.usd"; src = Usd.Stage.Open(str(usd))
    meta = dict(src.GetRootLayer().customLayerData)
    xc = UsdGeom.XformCache(); mp = src.GetPrimAtPath("/World/part_00/mesh_node"); M = np.array(xc.GetLocalToWorldTransform(mp))
    mesh = UsdGeom.Mesh(mp); V = np.array(mesh.GetPointsAttr().Get(), float); V = (np.c_[V, np.ones(len(V))] @ M)[:, :3]
    T = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    stp = UsdGeom.PrimvarsAPI(mp).GetPrimvar("st"); st_vals = stp.Get(); st_idx = np.array(stp.GetIndices()).reshape(-1, 3)
    body = src.GetPrimAtPath("/World/part_00"); mapi = UsdPhysics.MassAPI(body)
    c = np.array([(V[:, 0].min() + V[:, 0].max()) / 2, (V[:, 1].min() + V[:, 1].max()) / 2])
    V = np.c_[c + sf * (V[:, :2] - c), sf * V[:, 2]]          # uniform scale about the base centre (frame z = 0 at the base)
    pm = src.GetPrimAtPath("/World/part_00/PhysicsMaterials/part_00_material"); pma = UsdPhysics.MaterialAPI(pm)
    orig = {"mass_kg": float(mapi.GetMassAttr().Get()), "com_m": list(map(float, mapi.GetCenterOfMassAttr().Get())), "density": float(mapi.GetDensityAttr().Get() or 0),
            "diagonal_inertia": list(map(float, mapi.GetDiagonalInertiaAttr().Get())), "static_friction": float(pma.GetStaticFrictionAttr().Get()),
            "dynamic_friction": float(pma.GetDynamicFrictionAttr().Get()), "restitution": float(pma.GetRestitutionAttr().Get()),
            "colliders": "146 convex hulls of the closed cup+lid solid (no interior)", "up_axis": UsdGeom.GetStageUpAxis(src),
            "meters_per_unit": UsdGeom.GetStageMetersPerUnit(src), "extent_m": [list(map(float, V.min(0))), list(map(float, V.max(0)))],
            "visual_points": int(len(V)), "visual_triangles": int(len(T))}
    G = measure(V, T, c, sf)
    k, b = G["cone_k"], G["cone_b"]; rin = lambda z: k * np.asarray(z) + b - T_WALL
    head = HEADSPACE * sf                                     # full-fill rule scales with the cup (see module doc)
    z_floor = G["floor_underside_z_m"] + T_WALL; z_brim = G["brim_z_m"]; z_full = z_brim - head

    def vol(h, n=4000):
        z = np.linspace(z_floor, h, n); y = np.pi * rin(z) ** 2; return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(z)))
    v_full = vol(z_full); lo_, hi_ = z_floor, z_full
    for _ in range(60):
        mid = (lo_ + hi_) / 2; lo_, hi_ = (mid, hi_) if vol(mid) < 0.5 * v_full else (lo_, mid)
    z_half = (lo_ + hi_) / 2
    # ---- partition the scan into cup and lid triangles ---------------------------------------------------------
    cen = V[T].mean(1); rc = np.hypot(cen[:, 0] - c[0], cen[:, 1] - c[1])
    is_lid = (cen[:, 2] > LID_SPLIT["z_top"] * sf) | ((rc > LID_SPLIT["r_flange"] * sf) & (cen[:, 2] > LID_SPLIT["z_flange"] * sf))
    def subset(mask):
        Ts = T[mask]; used = np.unique(Ts); remap = -np.ones(len(V), int); remap[used] = np.arange(len(used))
        return V[used], remap[Ts], st_idx[mask].flatten()
    Vc, Tc, sc = subset(~is_lid); Vl, Tl, sl = subset(is_lid)
    # ---- synthesized cup interior: inner wall (cone - wall), floor, bead top annulus ----------------------------
    zi = np.linspace(z_floor, z_brim, 40); Pw, Fw = revolve(zi, rin(zi), c, flip=True)
    Pf, Ff = disc(float(rin(z_floor)), z_floor, c, up=True)
    Pa, Fa = revolve([z_brim, z_brim], [float(rin(z_brim)), G["bead_outer_r_m"]], c)
    # ---- mass split (total kept at the package's 20 g; split by scanned surface area = equal areal density) ------
    mc0, cc0, Ic0, Ac = shell_props(np.vstack([Vc]), Tc, 1.0); ml0, cl0, Il0, Al = shell_props(Vl, Tl, 1.0)
    # the synthesized inner wall is the same paper as the outer surface: include it in the cup shell distribution
    Pin = np.vstack([Pw, Pf]); Fin = np.vstack([Fw[:, [0, 1, 2]], Fw[:, [0, 2, 3]], Ff + len(Pw)])
    Vcs = np.vstack([Vc, Pin]); Tcs = np.vstack([Tc, Fin + len(Vc)])
    _, _, _, Acs = shell_props(Vcs, Tcs, 1.0)
    total = orig["mass_kg"] if rho_a is None else rho_a * (Acs + Al)      # 1.00x: package 20 g; scaled: 1.00x areal density x area
    m_lid = total * Al / (Acs + Al); m_cup = total - m_lid
    areal = total / (Acs + Al)
    mc, cc, Ic, _ = shell_props(Vcs, Tcs, m_cup); mlid, clid, Ilid, _ = shell_props(Vl, Tl, m_lid)
    # ---- liquid variants ---------------------------------------------------------------------------------------
    fills = {}
    for name, frac, zl in (("empty", 0.0, None), ("half", 0.5, z_half), ("full", 1.0, z_full)):
        if zl is None:
            m, com, I = mc, cc, Ic; liq = None
        else:
            lm, lc, lI, lv = liquid_props(rin, z_floor, zl, c, RHO_LIQUID); m, com, I = combine([(mc, cc, Ic), (lm, lc, lI)])
            liq = {"volume_ml": lv * 1e6, "mass_kg": lm, "com_m": lc.tolist(), "level_z_m": zl, "level_above_floor_m": zl - z_floor,
                   "headspace_below_brim_m": z_brim - zl, "surface_radius_m": float(rin(zl)), "inertia_about_own_com": np.diag(lI).tolist()}
        w, q = principal(I)
        fills[name] = {"fillFraction": frac, "liquid": liq, "payload_mass_kg": m, "payload_com_m": com.tolist(),
                       "payload_inertia_about_com": I.tolist(), "principal_inertia": w.tolist(),
                       "principal_axes_quat_wxyz": [q.GetReal(), *q.GetImaginary()]}
    if not write:
        return {"areal_density_kg_m2": areal, "area_cup_m2": Acs, "area_lid_m2": Al, "G": G, "fills": fills}
    # ---- write the open cup ----------------------------------------------------------------------------------------
    rel_src = Path("..") / ASSET / "simready_usd" / f"{ASSET}.usd"
    cup_path = out / f"{ASSET}_cup_open.usd"; s = Usd.Stage.CreateNew(str(cup_path))
    UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(s, 1.0); UsdPhysics.SetStageKilogramsPerUnit(s, 1.0)
    rootp = UsdGeom.Xform.Define(s, "/Cup").GetPrim(); s.SetDefaultPrim(rootp)
    s.GetRootLayer().customLayerData = {"crossbot_derived": {"source": f"{REPO}@{REVISION}/{ASSET}", "source_usd_sha256": sha(usd),
                                         "tool": "tools/assets/d00864_derive.py", "license": "CC-BY-4.0", "attribution": "To Go Cup (D00864), Palatial Platforms, CC-BY-4.0",
                                         "part": "open cup body (lid removed); interior synthesized", "liquid_model": LIQUID_MODEL}}
    UsdPhysics.RigidBodyAPI.Apply(rootp)        # no PhysX API overrides on the cup (fixture-validated defaults)
    looks = s.DefinePrim("/Cup/Looks", "Scope"); scanned = s.DefinePrim("/Cup/Looks/Scanned", "Material")
    scanned.GetReferences().AddReference(str(rel_src).replace("\\", "/"), "/World/Looks/SharedTextureMaterial")
    paper = preview_material(s, "/Cup/Looks/PaperInside", (0.86, 0.85, 0.82), 0.7)
    coffee = preview_material(s, "/Cup/Looks/Coffee", (0.20, 0.10, 0.05), 0.12)
    outer = write_mesh(s, "/Cup/visual_outer", Vc, Tc, st=st_vals, st_idx=sc)
    UsdShade.MaterialBindingAPI.Apply(outer.GetPrim()).Bind(UsdShade.Material(scanned))
    inner = write_mesh(s, "/Cup/visual_inner_wall", Pw, Fw, double_sided=True); UsdShade.MaterialBindingAPI.Apply(inner.GetPrim()).Bind(paper)
    flo = write_mesh(s, "/Cup/visual_inner_floor", Pf, Ff, double_sided=True); UsdShade.MaterialBindingAPI.Apply(flo.GetPrim()).Bind(paper)
    ann = write_mesh(s, "/Cup/visual_rim_top", Pa, Fa, double_sided=True); UsdShade.MaterialBindingAPI.Apply(ann.GetPrim()).Bind(paper)
    # open-container collider: wall slabs per measured band + floor; nothing spans the opening
    bands = [(0.0, G["base_ring_r_m"][0] - T_WALL, G["base_ring_r_m"][1], z_floor - T_WALL, G["base_ring_r_m"][0] - T_WALL, k * (z_floor) + b),
             (z_floor - T_WALL, None, None, G["sleeve_z_m"][0], None, None),
             (G["sleeve_z_m"][0], None, "sleeve", G["sleeve_z_m"][1], None, "sleeve"),
             (G["sleeve_z_m"][1], None, None, G["wall_top_z_m"], None, None),
             (G["wall_top_z_m"], None, "bead", z_brim, None, "bead")]
    cols = s.DefinePrim("/Cup/colliders", "Scope"); kc = 0
    for (z0, ri0, ro0, z1, ri1, ro1) in bands:
        def R_in(z, given): return given if given is not None else float(rin(max(z, z_floor)))
        def R_out(z, given):
            if given == "sleeve": return float(k * z + b + G["sleeve_thickness_m"])
            if given == "bead": return G["bead_outer_r_m"]
            return given if given is not None else float(k * z + b)
        for j in range(N_SEG):
            a0, a1 = 2 * math.pi * j / N_SEG, 2 * math.pi * (j + 1) / N_SEG
            P = annular_slab_pts(R_in(z0, ri0), R_out(z0, ro0), z0, R_in(z1, ri1), R_out(z1, ro1), z1, a0 - 0.002, a1 + 0.002, c)
            collider(s, f"/Cup/colliders/wall_{kc:03d}", P, BOX_F); kc += 1
    Pf2 = np.vstack([ring_pts(float(rin(z_floor)), z_floor - T_WALL, 32, c), ring_pts(float(rin(z_floor)), z_floor, 32, c)])
    collider(s, "/Cup/colliders/floor", Pf2, [[i, (i + 1) % 32, 32 + (i + 1) % 32, 32 + i] for i in range(32)]); kc += 1
    pmat = physics_material(s, "/Cup/PhysicsMaterial", orig["static_friction"], orig["dynamic_friction"], orig["restitution"])
    UsdShade.MaterialBindingAPI.Apply(rootp).Bind(pmat, UsdShade.Tokens.weakerThanDescendants, "physics")
    # fill variants
    vs = rootp.GetVariantSets().AddVariantSet("fill")
    for name in ("empty", "half", "full"):
        vs.AddVariant(name); vs.SetVariantSelection(name)
        with vs.GetVariantEditContext():
            f = fills[name]; set_mass(rootp, f["payload_mass_kg"], np.array(f["payload_com_m"]), np.array(f["payload_inertia_about_com"]))
            for kk, vv in (("crossbot:fillVariant", name), ("crossbot:fillFraction", float(f["fillFraction"])),
                           ("crossbot:liquidVolumeMl", float(f["liquid"]["volume_ml"]) if f["liquid"] else 0.0)):
                rootp.SetCustomDataByKey(kk, vv)
            if f["liquid"]:
                zl = f["liquid"]["level_z_m"]; zq = np.linspace(z_floor + 0.0002, zl, 24)
                Pb, Fb = revolve(zq, rin(zq) - 0.0002, c); Pt, Ft = disc(float(rin(zl)) - 0.0002, zl, c, up=True)
                lb = write_mesh(s, "/Cup/liquid_body", Pb, Fb, double_sided=True); UsdShade.MaterialBindingAPI.Apply(lb.GetPrim()).Bind(coffee)
                lt = write_mesh(s, "/Cup/liquid_surface", Pt, Ft, double_sided=True); UsdShade.MaterialBindingAPI.Apply(lt.GetPrim()).Bind(coffee)
    # "dynamic": starts empty (empty payload); LEVEL_STEPS hidden liquid meshes at fractions 1/N..1 of the usable full volume
    # for the brew-time fill change (collector shows one level and rewrites the payload mass props as the brew progresses)
    LEVEL_STEPS = 20
    vs.AddVariant("dynamic"); vs.SetVariantSelection("dynamic")
    with vs.GetVariantEditContext():
        f = fills["empty"]; set_mass(rootp, f["payload_mass_kg"], np.array(f["payload_com_m"]), np.array(f["payload_inertia_about_com"]))
        rootp.SetCustomDataByKey("crossbot:fillVariant", "dynamic"); rootp.SetCustomDataByKey("crossbot:fillFraction", 0.0)
        rootp.SetCustomDataByKey("crossbot:liquidLevelSteps", LEVEL_STEPS)
        s.DefinePrim("/Cup/liquid_levels", "Scope")
        for li in range(LEVEL_STEPS):          # not `k`: k is the cone slope captured by rin()
            frac = (li + 1) / LEVEL_STEPS; lo_, hi_ = z_floor, z_full
            for _ in range(60):
                mid = (lo_ + hi_) / 2; lo_, hi_ = (mid, hi_) if vol(mid) < frac * v_full else (lo_, mid)
            zl = (lo_ + hi_) / 2; zq = np.linspace(z_floor + 0.0002, zl, 16)
            Pb, Fb = revolve(zq, rin(zq) - 0.0002, c); Pt, Ft = disc(float(rin(zl)) - 0.0002, zl, c, up=True)
            base = f"/Cup/liquid_levels/level_{li:02d}"; g = UsdGeom.Xform.Define(s, base)
            g.GetPrim().SetCustomDataByKey("crossbot:fillFraction", frac); g.GetPrim().SetCustomDataByKey("crossbot:levelZ", float(zl))
            lb = write_mesh(s, base + "/body", Pb, Fb, double_sided=True); UsdShade.MaterialBindingAPI.Apply(lb.GetPrim()).Bind(coffee)
            lt = write_mesh(s, base + "/surface", Pt, Ft, double_sided=True); UsdShade.MaterialBindingAPI.Apply(lt.GetPrim()).Bind(coffee)
            UsdGeom.Imageable(g).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    vs.SetVariantSelection("empty"); s.GetRootLayer().Save()
    # ---- write the lid ---------------------------------------------------------------------------------------------
    lid_path = out / f"{ASSET}_lid.usd"; s2 = Usd.Stage.CreateNew(str(lid_path))
    UsdGeom.SetStageUpAxis(s2, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(s2, 1.0); UsdPhysics.SetStageKilogramsPerUnit(s2, 1.0)
    lr = UsdGeom.Xform.Define(s2, "/Lid").GetPrim(); s2.SetDefaultPrim(lr)
    s2.GetRootLayer().customLayerData = {"crossbot_derived": {"source": f"{REPO}@{REVISION}/{ASSET}", "source_usd_sha256": sha(usd),
                                          "tool": "tools/assets/d00864_derive.py", "license": "CC-BY-4.0", "attribution": "To Go Cup (D00864), Palatial Platforms, CC-BY-4.0",
                                          "part": "lid split from the scan in its seated pose (frame = cup frame); underside synthesized",
                                          "retention_model": "slip fit: no snap undercut in the scan; held only by gravity and the flange (measured radial clearance)"}}
    UsdPhysics.RigidBodyAPI.Apply(lr)
    if MAX_DEPEN_VEL is not None:
        apply_physx(lr, "PhysxRigidBodyAPI")
    s2.DefinePrim("/Lid/Looks", "Scope"); sc2 = s2.DefinePrim("/Lid/Looks/Scanned", "Material")
    sc2.GetReferences().AddReference(str(rel_src).replace("\\", "/"), "/World/Looks/SharedTextureMaterial")
    under = preview_material(s2, "/Lid/Looks/Underside", (0.05, 0.05, 0.055), 0.4)
    lv = write_mesh(s2, "/Lid/visual", Vl, Tl, st=st_vals, st_idx=sl); UsdShade.MaterialBindingAPI.Apply(lv.GetPrim()).Bind(UsdShade.Material(sc2))
    fin = G["lid_flange_inner_r_m"]; fout = G["lid_flange_outer_r_m"]; zc_ = G["lid_ceiling_z_m"]; zfb = G["lid_flange_bottom_z_m"]
    Pu, Fu = disc(min(fin.values()), zc_, c, up=False); lu = write_mesh(s2, "/Lid/visual_underside", Pu, Fu, double_sided=True)
    UsdShade.MaterialBindingAPI.Apply(lu.GetPrim()).Bind(under)
    s2.DefinePrim("/Lid/colliders", "Scope")
    zkeys = sorted(fin); zb = [z for z in zkeys if z / 1000 <= zc_]
    for i in range(len(zb) - 1):     # flange: measured inner (lead-in taper) and outer radius per 0.5 mm band
        z0, z1 = zb[i] / 1000, zb[i + 1] / 1000
        if i == 0: z0 = zfb
        for j in range(N_SEG):
            a0, a1 = 2 * math.pi * j / N_SEG, 2 * math.pi * (j + 1) / N_SEG
            P = annular_slab_pts(fin[zb[i]], max(fout[zb[i]], fin[zb[i]] + 0.0006), z0, fin[zb[i + 1]], max(fout[zb[i + 1]], fin[zb[i + 1]] + 0.0006), z1, a0 - 0.002, a1 + 0.002, c)
            collider(s2, f"/Lid/colliders/flange_{i:02d}_{j:02d}", P, BOX_F)
    # Top of the lid as TWO convex pieces. lid_v13 analysis: one hull of (dome points + a 40.5 mm ring at the ceiling)
    # turned the 11 deg dome into a 32 deg cone (the hull bridges the wide ring to the dome top), so pads squeezing the
    # "dome" met a steep wedge. Ceiling slab: flat disc from the measured ceiling to the dome foot, out to the flange top;
    # dome: the scanned dome points above its foot plus the foot ring at the measured dome radius.
    z_dome = zc_ + 0.0006 * sf
    w4 = 0.0004 * sf
    r_ceil = float(np.percentile(np.hypot(Vl[(Vl[:, 2] > zc_ - w4) & (Vl[:, 2] < zc_ + w4), 0] - c[0], Vl[(Vl[:, 2] > zc_ - w4) & (Vl[:, 2] < zc_ + w4), 1] - c[1]), 99))
    Pc = np.vstack([ring_pts(r_ceil, zc_, 48, c), ring_pts(r_ceil, z_dome, 48, c)])
    collider(s2, "/Lid/colliders/ceiling", Pc, [[i, (i + 1) % 48, 48 + (i + 1) % 48, 48 + i] for i in range(48)])
    dome_pts = Vl[Vl[:, 2] >= z_dome + 0.0004 * sf]; rd = np.hypot(dome_pts[:, 0] - c[0], dome_pts[:, 1] - c[1])
    r_foot = float(np.percentile(rd[dome_pts[:, 2] < z_dome + 0.0015 * sf], 99))
    hull_pts = np.vstack([dome_pts[::5], ring_pts(r_foot, z_dome, 48, c)]); Fh = [[0, i, i + 1] for i in range(1, len(hull_pts) - 1)]
    collider(s2, "/Lid/colliders/dome", hull_pts, Fh)
    # 3.9 g body squeezed by ~kg-scale fingers: cap the depenetration velocity so a solver overlap cannot launch it
    # (lid_v5/v6/v12/v13 ejections at metres per frame). Stability setting, not a friction change.
    if MAX_DEPEN_VEL is not None:
        lr.CreateAttribute("physxRigidBody:maxDepenetrationVelocity", Sdf.ValueTypeNames.Float).Set(MAX_DEPEN_VEL)
    lmat = physics_material(s2, "/Lid/PhysicsMaterial", orig["static_friction"], orig["dynamic_friction"], orig["restitution"])
    UsdShade.MaterialBindingAPI.Apply(lr).Bind(lmat, UsdShade.Tokens.weakerThanDescendants, "physics")
    wl = set_mass(lr, mlid, clid, Ilid); s2.GetRootLayer().Save()
    # ---- assembly preview (seated pose = scan pose) ------------------------------------------------------------------
    asm = out / f"{ASSET}_assembly_check.usda"; s3 = Usd.Stage.CreateNew(str(asm)); UsdGeom.SetStageUpAxis(s3, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(s3, 1.0)
    s3.DefinePrim("/World", "Xform"); cp = s3.DefinePrim("/World/Cup"); cp.GetReferences().AddReference(cup_path.name)
    lp = s3.DefinePrim("/World/Lid"); lp.GetReferences().AddReference(lid_path.name); s3.GetRootLayer().Save()
    clear_r = {z: fin[z] - G["bead_outer_r_m"] for z in fin if 97.5 * sf - 1e-6 <= z <= 100.0 * sf + 1e-6}
    rep = {"asset": {"id": ASSET, "repo": REPO, "revision": REVISION, "name": meta.get("SimReady_Metadata", {}).get("asset_name"),
                     "license": "CC-BY-4.0", "attribution": "To Go Cup (D00864) by Palatial Platforms, PalatialSim/palatial-nv-asset-library, CC-BY-4.0",
                     "source_usd_sha256": sha(usd), "package_manifest_verified": True, "upstream_metadata": {k: str(v) for k, v in meta.items()}},
           "original_physics": orig, "geometry": G, "assumptions": {"wall_thickness_m": T_WALL, "headspace_full_m": head, "liquid_density_kg_m3": RHO_LIQUID,
                                                                     "mass_split": ("package total 20 g kept; split cup/lid by scanned surface area (equal areal density)" if rho_a is None else
                                                                                    "1.00x areal density %.5f kg/m2 (package 20 g / 1.00x shell area) x scaled shell area; split cup/lid by area" % areal),
                                                                     "liquid_model": LIQUID_MODEL,
                                                                     "lid_retention": "slip fit, gravity only; the scan has no snap undercut, so a real lid's snap retention is NOT modelled"},
           "interior": {"floor_z_m": z_floor, "brim_z_m": z_brim, "inner_radius_floor_m": float(rin(z_floor)), "inner_radius_brim_m": float(rin(z_brim)),
                        "brim_full_volume_ml": vol(z_brim) * 1e6, "usable_full_volume_ml": v_full * 1e6, "full_level_z_m": z_full, "half_level_z_m": z_half,
                        "note": "interior = scanned outer paper cone (rms fit residual %.3f mm) minus the assumed wall; half = 50%% of the usable full volume, solved on the tapered profile" % (G["cone_rms_m"] * 1000)},
           "parts": {"cup": {"mass_kg": mc, "com_m": cc.tolist(), "inertia_about_com": Ic.tolist(), "visual_triangles": int(len(Tc)), "colliders": kc,
                             "collider_model": "open container: %d wall slabs (base ring, paper, sleeve, upper paper, bead) + floor slab; nothing spans the mouth" % (kc - 1)},
                     "lid": {"mass_kg": mlid, "com_m": clid.tolist(), "inertia_about_com": Ilid.tolist(), "principal_inertia": wl.tolist(), "visual_triangles": int(len(Tl)),
                             "collider_model": "flange slabs from the measured inner/outer flange radii per 0.5 mm + a flat ceiling slab (measured ceiling to the dome foot) + a dome hull (scanned dome points + foot ring)",
                             "stability": "PhysX defaults (no PhysX API overrides; round-4 fixtures showed the depenetration cap weakens the thin-slab fit)",
                             "radial_clearance_flange_to_bead_m": clear_r, "flange_lead_in_inner_r_m": {"bottom": fin[min(fin)], "at_bead": min(clear_r.values()) + G["bead_outer_r_m"]}}},
           "fill_variants": fills,
           "scale": {"factor": sf, "about": "cup base centre (frame origin), uniform x/y/z, cup and lid together",
                     "scanned_thickness_rule": "sleeve, rim bead and lid flange are scanned surface: they scale with s",
                     "assumed_wall_rule": "paper wall T_WALL %.4f m physical (not scaled); flange collider slab floor 0.6 mm physical" % T_WALL,
                     "headspace_rule": "full = brim - s x 10 mm (%.4f m)" % head, "areal_density_kg_m2": areal,
                     "shell_area_m2": {"cup_incl_synth_inner": Acs, "lid": Al}, "total_shell_mass_kg": total},
           "outputs": {}}
    for p in (cup_path, lid_path, asm):
        rep["outputs"][p.name] = sha(p)
    (out / "derived_report.json").write_text(json.dumps(rep, indent=1, default=float))
    return rep


if __name__ == "__main__":
    main()
