"""Collider-derived cup reset height (crossbot.datagen.spawn_height): pure geometry, transformed/scaled supports,
non-flat/overhang/overlap rejection, PhysX offset bookkeeping, USD collider extraction (pxr), the scene-dict hook,
the collector call paths, and the real D00154 drip-tray / D00864 cup geometry (skipped where assets are absent).
Geometry only: no PhysX is run here; simulated settling is validated separately."""
import json, math, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pytest

pytest.importorskip("scipy")
from crossbot.datagen import spawn_height as SH

REPO = os.path.join(os.path.dirname(__file__), "..")
CL = SH.DEFAULT_CLEARANCE_M


def box(cx, cy, z0, z1, hx, hy, yaw=0.0):
    R = SH.yaw_matrix(yaw)
    P = np.array([[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (z0, z1)], float)
    P[:, :2] = (R[:2, :2] @ P[:, :2].T).T
    P[:, 0] += cx; P[:, 1] += cy
    return P


def wedge(cx, cy, z_low, incline_deg, hx, hy, z_floor, axis=0):
    """Block whose top rises along +axis with the given incline (top = z_low at centre - hx)."""
    k = math.tan(math.radians(incline_deg)); P = []
    for x in (-hx, hx):
        for y in (-hy, hy):
            u = x if axis == 0 else y
            P += [[cx + x, cy + y, z_floor], [cx + x, cy + y, z_low + k * (u + hx)]]
    return np.array(P, float)


def cup(r_bot=0.027, r_top=0.04, h=0.10, z0=0.0, n=32, wall_segments=8):
    """Open cup as convex pieces like the derived D00864: base ring slabs + floor + one upper slab ring."""
    shapes = []
    a = np.linspace(0, 2 * math.pi, wall_segments + 1)
    for j in range(wall_segments):
        ang = np.linspace(a[j], a[j + 1], 4)
        P = []
        for zz, rr in ((z0, r_bot), (z0 + 0.01, r_bot + 0.0013)):
            for t in ang:
                for dr in (0.0, -0.0006):
                    P.append([(rr + dr) * math.cos(t), (rr + dr) * math.sin(t), zz])
        shapes.append(SH.Shape(f"base_{j}", P))
        P2 = []
        for zz, rr in ((z0 + 0.01, r_bot + 0.0013), (z0 + h, r_top)):
            for t in ang:
                for dr in (0.0, -0.0006):
                    P2.append([(rr + dr) * math.cos(t), (rr + dr) * math.sin(t), zz])
        shapes.append(SH.Shape(f"wall_{j}", P2))
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    F = [[(r_bot - 0.0006) * math.cos(v), (r_bot - 0.0006) * math.sin(v), z0 + zz] for zz in (0.0085, 0.0095) for v in t]
    shapes.append(SH.Shape("floor", F))
    return shapes


def gap_ok(obj, scene, xy, base_z, yaw=0.0, frame=0.0, scale=1.0):
    """(min vertical gap is >= ~clearance) checked independently with overlaps(): no overlap at spawn, overlap 1 mm lower."""
    rel = SH.object_points(obj, yaw, scale); o = np.array([xy[0], xy[1], base_z - frame])
    hit = lambda dz: any(SH.overlaps(s.points, C + o + [0, 0, dz]) for s in scene for C in rel)
    return (not hit(0.0)) and (not hit(-CL + 1e-5)) and hit(-CL - 2e-4)


# ------------------------------------------------------------------------------------------------ pure geometry
def test_column_top_box_and_point():
    S = box(0, 0, 0.0, 0.05, 0.1, 0.1)
    assert SH.hull_top_at(S, (0.03, -0.02)) == pytest.approx(0.05, abs=1e-9)
    assert SH.hull_top_at(S, (0.2, 0.0)) is None
    C = np.array([[0, 0, 0.0], [0.01, 0, 0.002]])
    assert SH.column_top(S, C, (0, 0)) == pytest.approx(0.05, abs=1e-9)      # lowest object point governs


def test_flat_box_support_exact_clearance():
    sup = [SH.Shape("tray", box(0.5, -0.1, 0.90, 0.9426, 0.09, 0.05))]
    obj = cup()
    r = SH.plan_spawn(obj, sup, (0.51, -0.105), 0.9426)
    assert r["ok"], r
    assert r["support_surface"]["class"] == "flat"
    assert r["spawn_base_z"] == pytest.approx(0.9426 + CL, abs=1e-7)
    assert r["legacy_signed_gap_m"] == pytest.approx(0.0, abs=1e-7)
    assert r["active_supports"] == ["tray"] and r["solver_rest_separation_m"] == 0.0
    assert r["expected_drop_to_rest_m"] == pytest.approx(CL, abs=1e-9)
    assert gap_ok(obj, sup, (0.51, -0.105), r["spawn_base_z"])


def test_initial_overlap_is_measured_not_assumed():
    sup = [SH.Shape("hull", box(0, 0, 0.90, 0.9476, 0.09, 0.09))]     # hull top 5 mm above the spec height
    r = SH.plan_spawn(cup(), sup, (0, 0), 0.9426)
    assert r["ok"] and r["legacy_signed_gap_m"] == pytest.approx(-0.005, abs=1e-7)
    assert r["spawn_base_z"] == pytest.approx(0.9476 + CL, abs=1e-7)
    sup2 = [SH.Shape("low", box(0, 0, 0.90, 0.9406, 0.09, 0.09))]     # support 2 mm BELOW spec: positive gap, cup lowered
    r2 = SH.plan_spawn(cup(), sup2, (0, 0), 0.9426)
    assert r2["legacy_signed_gap_m"] == pytest.approx(0.002, abs=1e-7) and r2["delta_from_nominal_m"] == pytest.approx(-0.002 + CL, abs=1e-7)


@pytest.mark.parametrize("yaw_sup,yaw_cup,scale", [(0, 0, 1.0), (37.0, 0, 1.0), (180.0, 90.0, 0.75), (-17.8, 12.0, 0.85), (201.9, 5.0, 0.9)])
def test_rotated_station_and_scaled_cup(yaw_sup, yaw_cup, scale):
    c = SH.yaw_matrix(yaw_sup)[:2, :2] @ np.array([0.08, -0.02]) + np.array([0.7, -0.03])   # cup spot in the rotated station
    sup = [SH.Shape("tray", box(*c, 0.90, 0.9426, 0.10, 0.06, yaw=yaw_sup)),
           SH.Shape("body", box(*(SH.yaw_matrix(yaw_sup)[:2, :2] @ np.array([0.08, -0.12]) + [0.7, -0.03]), 0.9426, 1.2, 0.12, 0.03, yaw=yaw_sup))]
    obj = cup()
    r = SH.plan_spawn(obj, sup, c, 0.9426, yaw_deg=yaw_cup, scale=scale)
    assert r["ok"], r
    assert r["spawn_base_z"] == pytest.approx(0.9426 + CL, abs=1e-7)
    assert "body" not in r["active_supports"]
    assert gap_ok(obj, sup, c, r["spawn_base_z"], yaw=yaw_cup, scale=scale)


def test_object_origin_offset_and_frame_base_z():
    """Collider bottom 3 mm ABOVE the prim origin (e.g. an origin at a recessed floor or an authored frame) -> base must
    account for it; frame_base_z shifts prim vs scene-dict base consistently."""
    sup = [SH.Shape("tray", box(0, 0, 0.9, 0.9426, 0.09, 0.09))]
    obj = cup(z0=0.003)
    r = SH.plan_spawn(obj, sup, (0, 0), 0.9426)
    assert r["object_collider_min_z_local_m"] == pytest.approx(0.003, abs=1e-9)
    assert r["spawn_base_z"] == pytest.approx(0.9426 - 0.003 + CL, abs=1e-7)
    assert gap_ok(obj, sup, (0, 0), r["spawn_base_z"])
    # an asset authored in another frame (colliders start frame_base_z above the prim origin, like the lid file):
    # same physical base height in the scene dict
    r2 = SH.plan_spawn(cup(z0=0.0933 + 0.003), sup, (0, 0), 0.9426, frame_base_z=0.0933)
    assert r2["spawn_base_z"] == pytest.approx(r["spawn_base_z"], abs=1e-7)


def test_scale_applies_to_origin_offset():
    sup = [SH.Shape("tray", box(0, 0, 0.9, 0.9426, 0.09, 0.09))]
    obj = cup(z0=-0.004)                                             # origin 4 mm above the collider bottom
    r = SH.plan_spawn(obj, sup, (0, 0), 0.9426, scale=0.75)
    assert r["spawn_base_z"] == pytest.approx(0.9426 + 0.75 * 0.004 + CL, abs=1e-7)
    assert gap_ok(obj, sup, (0, 0), r["spawn_base_z"], scale=0.75)


def test_inclined_plane_highest_point_and_reject_policy():
    sup = [SH.Shape("ramp", wedge(0, 0, 0.944, 3.1, 0.07, 0.06, 0.90))]
    obj = cup()
    r = SH.plan_spawn(obj, sup, (0, 0), 0.9426, inclined_policy="highest_point")
    assert r["ok"], r
    s = r["support_surface"]
    assert s["class"] == "inclined_planar" and s["incline_deg"] == pytest.approx(3.1, abs=0.05)
    assert r["expected_rest_tilt_deg"] == pytest.approx(3.1, abs=0.05)
    assert r["gap_range_over_footprint_m"][0] == pytest.approx(CL) and r["gap_range_over_footprint_m"][1] > CL + 0.002
    assert gap_ok(obj, sup, (0, 0), r["spawn_base_z"])
    rj = SH.plan_spawn(obj, sup, (0, 0), 0.9426, inclined_policy="reject")
    assert not rj["ok"] and rj["reason"] == "support_inclined_under_footprint"
    with pytest.raises(ValueError):
        SH.plan_spawn(obj, sup, (0, 0), 0.9426, inclined_policy="guess")


def test_non_planar_support_rejected():
    a = wedge(-0.035, 0, 0.940, 3.0, 0.0352, 0.06, 0.90)                 # rises towards x = 0 (slight overlap: no seam)
    ridge = [SH.Shape("a", a), SH.Shape("b", a * [-1, 1, 1])]          # mirror: a roof ridge under the cup centre
    r = SH.plan_spawn(cup(), ridge, (0, 0), 0.9426)
    assert not r["ok"] and r["reason"] == "support_not_planar_under_footprint", r


def test_overhang_rejected():
    sup = [SH.Shape("ledge", box(-0.05, 0, 0.9, 0.9426, 0.05, 0.1))]   # ends at x = 0: cup centre on the edge
    r = SH.plan_spawn(cup(), sup, (0.0, 0.0), 0.9426)
    assert not r["ok"] and r["reason"] == "footprint_overhangs_support"


def test_overhead_collider_is_not_a_support_but_lateral_overlap_rejects():
    tray = SH.Shape("tray", box(0, 0, 0.9, 0.9426, 0.1, 0.1))
    head = SH.Shape("head", box(0, 0, 1.06, 1.10, 0.05, 0.05))           # 118 mm above the tray, cup 100 mm tall
    r = SH.plan_spawn(cup(), [tray, head], (0, 0), 0.9426)
    assert r["ok"] and r["active_supports"] == ["tray"] and r["spawn_base_z"] < 0.95
    wall = SH.Shape("wall", box(0.035, 0, 0.9426, 1.2, 0.01, 0.1))       # body wall cutting into the cup side
    r2 = SH.plan_spawn(cup(), [tray, wall], (0, 0), 0.9426)
    assert not r2["ok"] and r2["reason"] == "overlap_at_spawn_pose" and r2["overlapping"] == ["wall"]


def test_low_overhead_collider_overlaps_after_lift_rejects():
    tray = SH.Shape("tray", box(0, 0, 0.9, 0.9476, 0.1, 0.1))
    head = SH.Shape("head", box(0, 0, 1.0466, 1.10, 0.05, 0.05))         # fits at the spec height, not after the 5.75 mm lift
    r = SH.plan_spawn(cup(), [tray, head], (0, 0), 0.9426)
    assert not r["ok"] and r["reason"] == "overlap_at_spawn_pose" and "head" in r["overlapping"]


def test_no_support_and_out_of_bound():
    r = SH.plan_spawn(cup(), [SH.Shape("far", box(1.0, 1.0, 0.9, 0.94, 0.05, 0.05))], (0, 0), 0.9426)
    assert not r["ok"] and r["reason"] == "no_support_under_footprint"
    r2 = SH.plan_spawn(cup(), [SH.Shape("deep", box(0, 0, 0.8, 0.92, 0.1, 0.1))], (0, 0), 0.9426)
    assert not r2["ok"] and r2["reason"] == "required_height_outside_bound"


def test_rest_offsets_reported_separately_from_geometric_gap():
    sup = [SH.Shape("tray", box(0, 0, 0.9, 0.9426, 0.1, 0.1), rest_offset=0.0005, contact_offset=0.004)]
    obj = [SH.Shape(s.name, s.points, rest_offset=0.0004) for s in cup()]
    r = SH.plan_spawn(obj, sup, (0, 0), 0.9426)
    assert r["spawn_signed_gap_m"] == pytest.approx(CL)                 # geometry is unchanged by offsets
    assert r["solver_rest_separation_m"] == pytest.approx(0.0009)
    assert r["rest_exceeds_clearance"] is True and r["expected_drop_to_rest_m"] == pytest.approx(CL - 0.0009, abs=1e-9)
    assert 0.004 in r["contact_offsets_authored"]


def test_clearance_must_be_in_requested_range():
    sup = [SH.Shape("tray", box(0, 0, 0.9, 0.9426, 0.1, 0.1))]
    for c in (0.0, 0.0004, 0.005):
        with pytest.raises(ValueError):
            SH.plan_spawn(cup(), sup, (0, 0), 0.9426, clearance=c)
    assert SH.plan_spawn(cup(), sup, (0, 0), 0.9426, clearance=0.0005)["spawn_base_z"] == pytest.approx(0.9431)
    assert SH.plan_spawn(cup(), sup, (0, 0), 0.9426, clearance=0.001)["spawn_base_z"] == pytest.approx(0.9436)


def test_global_aabb_and_visual_shortcuts_disagree():
    """Mutation guard: the machine AABB top or a fixed +5 mm would give a different answer than the colliders."""
    tray = SH.Shape("tray", box(0, 0, 0.9, 0.9441, 0.1, 0.1)); body = SH.Shape("body", box(0, 0.15, 0.9, 1.267, 0.14, 0.05))
    r = SH.plan_spawn(cup(), [tray, body], (0, 0), 0.9426)
    aabb_top = max(s.points[:, 2].max() for s in (tray, body))
    assert r["spawn_base_z"] == pytest.approx(0.9441 + CL, abs=1e-7)
    assert abs(r["spawn_base_z"] - (aabb_top + CL)) > 0.3 and abs(r["spawn_base_z"] - (0.9426 + 0.005)) > 0.0025


# ------------------------------------------------------------------------------------------------ USD extraction (pxr)
def _stage():
    pxr = pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom
    st = Usd.Stage.CreateInMemory(); UsdGeom.SetStageUpAxis(st, "Z"); UsdGeom.SetStageMetersPerUnit(st, 1.0)
    return st


def _mesh(st, path, P, collide=True, approx="convexHull"):
    from pxr import UsdGeom, UsdPhysics, Gf
    m = UsdGeom.Mesh.Define(st, path); m.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in P])
    m.CreateFaceVertexCountsAttr([3]); m.CreateFaceVertexIndicesAttr([0, 1, 2])
    if collide:
        UsdPhysics.CollisionAPI.Apply(m.GetPrim()); UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr(approx)
    return m


def test_collision_shapes_world_transform_scale_and_filters():
    st = _stage()
    from pxr import UsdGeom, Gf, Sdf
    h = UsdGeom.Xform.Define(st, "/W/env/Machine"); xf = UsdGeom.Xformable(h)
    xf.AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 0.9)); xf.AddRotateZOp().Set(90.0); xf.AddScaleOp().Set(Gf.Vec3f(2.0, 1.0, 0.5))
    unit = box(0, 0, 0.0, 0.1, 0.05, 0.05)
    _mesh(st, "/W/env/Machine/col", unit)
    _mesh(st, "/W/env/Machine/visual", unit - [0, 0, 0.01], collide=False)                 # visual mesh ignored
    off = _mesh(st, "/W/env/Machine/off", unit); off.GetPrim().CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool).Set(False)
    dec = _mesh(st, "/W/env/Machine/dec", unit, approx="convexDecomposition")
    ro = _mesh(st, "/W/env/Machine/ro", unit); ro.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.001)
    sh = {s.name.split("/")[-1]: s for s in SH.collision_shapes(st, "/W/env/Machine", translate=(1.0, 0.0, 0.0))}
    assert set(sh) == {"col", "dec", "ro"}
    P = sh["col"].points
    # local (x,y,z) -> scale (2x, y, 0.5z) -> rotZ90 (-y, 2x) -> +(1,2,0.9) -> -(1,0,0)
    exp = np.c_[-unit[:, 1], 2 * unit[:, 0], 0.5 * unit[:, 2]] + [0.0, 2.0, 0.9]
    assert np.allclose(np.sort(P, axis=0), np.sort(exp, axis=0), atol=1e-6)
    assert sh["dec"].approximate and sh["dec"].kind == "mesh:convexDecomposition"
    assert sh["ro"].rest_offset == pytest.approx(0.001) and sh["col"].rest_offset is None


def _write_cup_usd(tmp_path, z0=0.0, frame_offset=(0.0, 0.0, 0.0)):
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    p = str(tmp_path / "cup.usda"); st = Usd.Stage.CreateNew(p); UsdGeom.SetStageUpAxis(st, "Z")
    root = UsdGeom.Xform.Define(st, "/Cup"); st.SetDefaultPrim(root.GetPrim()); UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    cols = UsdGeom.Xform.Define(st, "/Cup/colliders"); UsdGeom.Xformable(cols).AddTranslateOp().Set(Gf.Vec3d(*frame_offset))
    for i, s in enumerate(cup(z0=z0)):
        _mesh(st, f"/Cup/colliders/c{i:02d}", s.points)
    _mesh(st, "/Cup/visual_outer", cup(z0=z0 - 0.002)[0].points, collide=False)
    st.GetRootLayer().Save(); return p


def test_object_shapes_relative_to_default_prim(tmp_path):
    pytest.importorskip("pxr")
    p = _write_cup_usd(tmp_path, z0=0.0, frame_offset=(0.0, 0.0, 0.0015))
    shapes = SH.object_shapes_from_usd(p)
    assert len(shapes) == len(cup())
    assert min(s.points[:, 2].min() for s in shapes) == pytest.approx(0.0015, abs=1e-7)   # colliders, not the lower visual


def test_apply_hook_updates_only_under_spout_z(tmp_path, monkeypatch):
    st = _stage()
    p = _write_cup_usd(tmp_path)
    from pxr import UsdGeom, Gf
    m = UsdGeom.Xform.Define(st, "/W/env_3/Magnifica"); UsdGeom.Xformable(m).AddTranslateOp().Set(Gf.Vec3d(5.0, 0.0, 0.0))
    _mesh(st, "/W/env_3/Magnifica/tray", box(-0.6, -0.05, 0.90, 0.9476, 0.09, 0.09))
    cp = [-0.6, -0.05, 0.9426]
    o = {"id": "cup0", "role": "target", "yaw_deg": 20.0, "pos": [-0.596, -0.053, 0.9426], "asset": {"part": "cup", "usd": p, "frame_base_z": 0.0}}
    sc = {"objects": [dict(o, pos=list(o["pos"]))]}
    monkeypatch.setenv(SH.MODE_ENV, "collider")
    r = SH.apply_under_spout_spawn(sc, st, "/W/env_3/Magnifica", cp, table_offset=(5.0, 0.0, 0.0))
    assert r["ok"] and sc["spawn_height"] is r
    assert sc["objects"][0]["pos"][:2] == o["pos"][:2]
    assert sc["objects"][0]["pos"][2] == pytest.approx(0.9476 + CL, abs=1e-7) and sc["objects"][0]["zero_initial_velocity"]
    sc2 = {"objects": [dict(o, pos=list(o["pos"]))]}
    monkeypatch.setenv(SH.MODE_ENV, "legacy")
    r2 = SH.apply_under_spout_spawn(sc2, st, "/W/env_3/Magnifica", cp, table_offset=(5.0, 0.0, 0.0))
    assert r2["mode"] == "legacy" and sc2["objects"][0]["pos"][2] == 0.9426 and r2["legacy_signed_gap_m"] == pytest.approx(-0.005, abs=1e-7)
    sc3 = {"objects": [dict(o, pos=[-0.3, 0.2, 0.90])]}                         # table cup: untouched
    monkeypatch.setenv(SH.MODE_ENV, "collider")
    assert SH.apply_under_spout_spawn(sc3, st, "/W/env_3/Magnifica", cp, table_offset=(5.0, 0.0, 0.0)) is None
    assert sc3["objects"][0]["pos"] == [-0.3, 0.2, 0.90] and "spawn_height" not in sc3
    monkeypatch.setenv(SH.MODE_ENV, "bogus")
    with pytest.raises(ValueError):
        SH.apply_under_spout_spawn({"objects": [dict(o, pos=list(o["pos"]))]}, st, "/W/env_3/Magnifica", cp, table_offset=(5.0, 0.0, 0.0))


def test_zero_velocities_authored():
    st = _stage()
    from pxr import UsdGeom, UsdPhysics
    prim = UsdGeom.Xform.Define(st, "/Cup").GetPrim(); UsdPhysics.RigidBodyAPI.Apply(prim)
    SH.zero_velocities(prim)
    assert tuple(prim.GetAttribute("physics:velocity").Get()) == (0, 0, 0)
    assert tuple(prim.GetAttribute("physics:angularVelocity").Get()) == (0, 0, 0)


# ------------------------------------------------------------------------------------------------ call paths (source)
def _src(rel):
    return open(os.path.join(REPO, rel), encoding="utf-8").read()


def test_multitable_applies_spawn_fix_before_every_reset():
    s = _src("tools/datagen/multitable.py").splitlines()
    idx = [i for i, l in enumerate(s) if "c.T.reset(sc" in l]
    assert len(idx) == 2
    for i in idx:
        assert "spawn_fix(c, sc)" in s[i - 1], s[i - 1]
    src = "\n".join(s)
    assert "invalid_reset: spawn_height" in src and '"spawn_height": sc.get("spawn_height")' in src
    assert "settle_metrics(ep, o0, bp)" in src
    # spawn_fix runs after fill and scale are final
    blk = src[src.index("adj = adjust_spout_cup(sc)"):src.index("c.T.reset(sc, {n: rg.path for n, rg in c.rigs.items()}, c.rig_nominal, lights=False)")]
    assert blk.index("OBJ.set_fill") < blk.index("OBJ.set_scale") < blk.index("spawn_fix(c, sc)")


def test_collect_applies_spawn_fix_before_reset_and_task_zeroes_velocity():
    s = _src("tools/datagen/collect.py")
    i, j = s.index("SH_.apply_under_spout_spawn(sc, T.stage, T.machine_path"), s.index("T.reset(sc, {n: rg.path for n, rg in rigs.items()}, rig_nominal)")
    assert i < j and "invalid_reset: spawn_height" in s[i:j]
    t = _src("envs/tasks/coffee_station_task.py")
    assert 'if o.get("zero_initial_velocity"):' in t and "zero_velocities(prim)" in t


# ------------------------------------------------------------------------------------------------ real assets (offline)
def _real():
    pytest.importorskip("pxr")
    sys.path[:0] = [os.path.join(REPO, "tools", "envs"), os.path.join(REPO, "tools", "datagen")]
    try:
        import build_coffee_lab as bcl, coffee_layout as cl
        bcl._asset_file(cl.load(), "espresso_visual")
        from crossbot.datagen import objects as OBJ
        for s in (0.75, 1.0):
            if not os.path.exists(OBJ.asset_block("d00864_cup", "empty", s)["usd"]):
                raise FileNotFoundError(s)
    except (FileNotFoundError, KeyError) as e:
        pytest.skip(f"real assets not present: {e}")
    from tools.datagen import spawn_height_report as REP
    return REP


@pytest.mark.parametrize("layout,scale", [((0.72, -0.036, 180.0), 0.75), ((-0.683, 0.055, -17.8), 0.85), ((-0.72, -0.036, 0.0), 0.9)])
def test_real_d00154_tray_is_an_inclined_hull_above_spec(layout, scale):
    """Pins the geometric finding: the support under the cup is part_00/Collider_2, a convex hull whose top is a ~3.1 deg
    ramp 3-7 mm above the spec drip-tray height, so the legacy spawn starts 5-7 mm inside it."""
    REP = _real()
    from pxr import Usd, UsdGeom
    from crossbot.datagen import multitable as MT, objects as OBJ
    geo = MT.table_geometry(*layout)
    st = Usd.Stage.CreateInMemory(); UsdGeom.SetStageUpAxis(st, "Z")
    mp = REP.build_machine(st, "/World/Magnifica", geo["machine"]["pos"][0], geo["machine"]["pos"][1], geo["machine"]["facing"], geo["top"])
    cp = geo["machine"]["features"]["cup_place"]
    shapes = SH.near(SH.collision_shapes(st, mp), cp[:2], 0.09)
    obj = SH.object_shapes_from_usd(OBJ.asset_block("d00864_cup", "empty", scale)["usd"])
    r = SH.plan_spawn(obj, shapes, cp[:2], float(cp[2]), inclined_policy="highest_point")
    assert r["ok"], r
    assert -0.0080 < r["legacy_signed_gap_m"] < -0.0045
    assert r["support_surface"]["class"] == "inclined_planar" and 2.8 < r["support_surface"]["incline_deg"] < 3.4
    assert len(r["active_supports"]) == 1 and r["active_supports"][0].endswith("part_00/Colliders/Collider_2")
    assert r["spawn_signed_gap_m"] == pytest.approx(CL) and r["solver_rest_separation_m"] == 0.0
    assert r["active_supports_over_hull_vertex_limit"]          # 331-vertex hull: PhysX cooking may simplify it (sim check)


def test_real_100_cup_at_nominal_xy_overlaps_machine_body_and_is_rejected():
    """At 1.00x the cup at the outlet feature xy already overlaps the body front collider (~2 mm) at the LEGACY pose;
    the hook must reject (invalid reset), not lift it and not move xy."""
    REP = _real()
    from pxr import Usd, UsdGeom
    from crossbot.datagen import multitable as MT, objects as OBJ
    geo = MT.table_geometry(-0.72, -0.036, 0.0)
    st = Usd.Stage.CreateInMemory(); UsdGeom.SetStageUpAxis(st, "Z")
    mp = REP.build_machine(st, "/World/Magnifica", geo["machine"]["pos"][0], geo["machine"]["pos"][1], geo["machine"]["facing"], geo["top"])
    cp = geo["machine"]["features"]["cup_place"]
    shapes = SH.near(SH.collision_shapes(st, mp), cp[:2], 0.09)
    obj = SH.object_shapes_from_usd(OBJ.asset_block("d00864_cup", "empty", 1.0)["usd"])
    r = SH.plan_spawn(obj, shapes, cp[:2], float(cp[2]))
    assert not r["ok"] and r["reason"] == "overlap_at_spawn_pose"
    assert any(n.endswith("part_00/Colliders/Collider_4") for n in r["overlapping"])
    assert any(n.endswith("part_00/Colliders/Collider_4") for n in r["legacy_pose_non_support_overlaps"])


def test_object_yaw_matters_for_asymmetric_footprint():
    bar = [SH.Shape("bar", box(0, 0, 0.0, 0.02, 0.06, 0.01))]          # 120 x 20 mm footprint
    sup = [SH.Shape("ledge", box(0, 0, 0.9, 0.9426, 0.07, 0.03))]      # 140 x 60 mm support
    assert SH.plan_spawn(bar, sup, (0, 0), 0.9426, yaw_deg=0.0)["ok"]
    r = SH.plan_spawn(bar, sup, (0, 0), 0.9426, yaw_deg=90.0)            # long axis now sticks out over both edges
    assert not r["ok"] and r["reason"] == "footprint_overhangs_support"



def test_fixture_cells_cup_world_pose_above_own_support_and_double_offset_caught():
    """Regression for the sim check's frame bug (cup translate = pos + cell offset under an env root already at the
    offset): every released cup must sit above ITS OWN cell's support; the double-offset pose must fail the guard."""
    st = _stage()
    from pxr import UsdGeom, Gf
    cp = [-0.6334, -0.0574, 0.9426]
    offs = [np.array([3.0 * (k % 3), 3.0 * (k // 3), 0.0]) for k in range(5)]
    for k, off in enumerate(offs):
        root = f"/World/env_{k:03d}"; UsdGeom.Xform.Define(st, root); UsdGeom.Xformable(st.GetPrimAtPath(root)).AddTranslateOp().Set(Gf.Vec3d(*off))
        UsdGeom.Xform.Define(st, root + "/Magnifica"); _mesh(st, root + "/Magnifica/tray", box(cp[0], cp[1], 0.90, 0.9476, 0.09, 0.09))
        UsdGeom.Xform.Define(st, root + "/cup"); UsdGeom.Xform.Define(st, root + "/cup_bad")
        SH.author_reset_pose(st, root + "/cup", [cp[0], cp[1], 0.9476 + CL])
        SH.author_reset_pose(st, root + "/cup_bad", list(np.asarray([cp[0], cp[1], 0.9476 + CL]) + off))   # the v1/v2 mistake
    for k, off in enumerate(offs):
        root = f"/World/env_{k:03d}"
        sup = SH.collision_shapes(st, root + "/Magnifica")
        w = SH.world_position(st, root + "/cup")
        assert np.allclose(w, np.array([cp[0], cp[1], 0.9476 + CL]) + off, atol=1e-9)
        g = SH.over_own_support(w, sup)
        assert g["ok"] and g["height_above_support_m"] == pytest.approx(CL, abs=1e-7)
        leg = SH.over_own_support(w - [0, 0, 0.005 + CL], sup)                  # legacy-like start 5 mm inside: still its own cell
        assert leg["ok"] and leg["height_above_support_m"] == pytest.approx(-0.005, abs=1e-7)
        bad = SH.over_own_support(SH.world_position(st, root + "/cup_bad"), sup)
        assert (not bad["ok"]) if k > 0 else bad["ok"]          # env_000 (zero offset) is the only cell the bug left intact


def test_physics_scene_report_keeps_exactly_one():
    st = _stage()
    from pxr import UsdPhysics
    UsdPhysics.Scene.Define(st, "/World/physicsScene")
    for k in range(3):
        UsdPhysics.Scene.Define(st, f"/World/env_{k:03d}/Magnifica/asset/Body/EspressoMesh/physicsScene")
    r0 = SH.physics_scene_report(st, fix=False)
    assert not r0["ok"] and len(r0["active_scenes"]) == 4
    r = SH.physics_scene_report(st)
    assert r["ok"] and r["active_scenes"] == ["/World/physicsScene"] and len(r["deactivated"]) == 3
