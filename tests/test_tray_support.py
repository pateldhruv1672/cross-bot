"""Versioned drip-tray support collider (crossbot.datagen.tray_support, flat_v1): pure clipping, native mode unchanged,
flat_v1 geometry against the pinned D00154 asset (skipped where it is absent), call paths. Geometry only, no PhysX."""
import hashlib, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pytest

pytest.importorskip("scipy")
from crossbot.datagen import tray_support as TS
from crossbot.datagen import spawn_height as SH

REPO = os.path.join(os.path.dirname(__file__), "..")
CUBE = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)


def test_clip_convex_box_cases():
    Q = TS.clip_convex(CUBE, [0, 0, 1], 0.25)
    assert np.allclose(Q.min(0), [0, 0, 0]) and np.allclose(Q.max(0), [1, 1, 0.25]) and len(Q) == 8
    assert TS.clip_convex(CUBE, [0, 0, 1], -0.1) is None
    assert len(TS.clip_convex(CUBE, [0, 0, 1], 2.0)) == 8
    T = TS.clip_convex(CUBE, [1, 1, 1], 1.0)                 # corner tetrahedron: x+y+z <= 1
    assert len(T) == 4 and np.all(T.sum(1) <= 1 + 1e-9)


def test_clip_pieces_stay_inside_source_hull():
    from scipy.spatial import ConvexHull
    rng = np.random.default_rng(0); P = rng.normal(size=(200, 3))
    eq = ConvexHull(P).equations
    for nrm, off in (([0, 0, 1], 0.2), ([1, -1, 0], 0.3), ([0, -1, 0], -0.5)):
        Q = TS.clip_convex(P, nrm, off)
        assert np.all(Q @ np.asarray(nrm) <= off + 1e-9)
        assert np.all(Q @ eq[:, :3].T + eq[:, 3] <= 1e-9)


def test_mode_env(monkeypatch):
    monkeypatch.delenv(TS.MODE_ENV, raising=False); assert TS.mode() == "native"
    monkeypatch.setenv(TS.MODE_ENV, "flat_v1"); assert TS.mode() == "flat_v1"
    monkeypatch.setenv(TS.MODE_ENV, "ramp"); 
    with pytest.raises(ValueError):
        TS.mode()


def test_call_paths():
    src = open(os.path.join(REPO, "tools/envs/coffee_station.py"), encoding="utf-8").read()
    assert "_TS.apply_mode(stage, bp)" in src and 'SetCustomDataByKey("crossbot:tray_support"' in src
    assert '"tray_support": __import__("crossbot.datagen.tray_support"' in open(os.path.join(REPO, "tools/datagen/multitable.py"), encoding="utf-8").read()
    assert 'meta["tray_support"] = _TS.mode()' in open(os.path.join(REPO, "tools/datagen/collect.py"), encoding="utf-8").read()


# ------------------------------------------------------------------------------------------------ real asset
def _machine(monkeypatch, mode, pose=None):
    pytest.importorskip("pxr")
    sys.path[:0] = [os.path.join(REPO, "tools", "envs"), os.path.join(REPO, "tools", "datagen")]
    try:
        import build_coffee_lab as bcl, coffee_layout as cl
        f = bcl._asset_file(cl.load(), "espresso_visual")
    except (FileNotFoundError, KeyError, ImportError) as e:
        pytest.skip(f"D00154 asset not present: {e}")
    monkeypatch.setenv(TS.MODE_ENV, mode)
    from pxr import Usd, UsdGeom
    st = Usd.Stage.CreateInMemory(); UsdGeom.SetStageUpAxis(st, "Z")
    if pose is None:
        import coffee_station as cs
        mats = {k: bcl._material(st, k, c, 0.4) for k, c in (("silver", (.7, .7, .7)), ("black", (0, 0, 0)), ("darkgrey", (.1, .1, .1)), ("stand", (0, 0, 0)))}
        UsdGeom.Xform.Define(st, "/M"); cs.build_magnifica(st, "/M/asset", mats, articulated=True)
        return st, "/M/asset", None, f
    from crossbot.datagen import multitable as MT
    from tools.datagen.spawn_height_report import build_machine
    geo = MT.table_geometry(*pose)
    mp = build_machine(st, "/World/Magnifica", geo["machine"]["pos"][0], geo["machine"]["pos"][1], geo["machine"]["facing"], geo["top"])
    return st, mp, geo, f


def _shapes(st, root, **kw):
    return {s.name.split("/asset/")[-1]: s for s in SH.collision_shapes(st, root, **kw)}


def test_native_is_unchanged_and_asset_file_untouched(monkeypatch):
    st, mp, _, f = _machine(monkeypatch, "native")
    from pxr import Usd
    h0 = hashlib.sha256(open(f, "rb").read()).hexdigest()
    sh = _shapes(st, mp, relative_to=mp)
    assert "Body/EspressoMesh/part_00/Colliders/Collider_2" in sh and not any(TS.GROUP in k for k in sh)
    assert st.GetPrimAtPath(mp).GetCustomDataByKey("crossbot:tray_support") == "native"
    st2, mp2, _, _ = _machine(monkeypatch, "flat_v1")
    assert st2.GetPrimAtPath(mp2).GetCustomDataByKey("crossbot:tray_support") == "flat_v1"
    assert hashlib.sha256(open(f, "rb").read()).hexdigest() == h0              # never written


def test_flat_v1_geometry(monkeypatch):
    from scipy.spatial import ConvexHull
    st0, mp0, _, _ = _machine(monkeypatch, "native")
    d = TS.design(st0, mp0 + "/Body")
    nat = _shapes(st0, mp0, relative_to=mp0)
    st, mp, _, _ = _machine(monkeypatch, "flat_v1")
    fl = _shapes(st, mp, relative_to=mp)
    removed = {"Body/EspressoMesh/" + r for r in d["removed"]}
    assert "Body/EspressoMesh/" + TS.PLINTH_HULL in removed
    assert removed.isdisjoint(fl)                                          # disabled colliders are not simulated
    # every retained native collider is byte-identical
    for k, s in nat.items():
        if k not in removed:
            assert k in fl and np.allclose(fl[k].points, s.points, atol=0)
    # slab = visible grid
    sl = d["slab"]; slab = fl[f"Body/{TS.GROUP}/slab"].points
    assert slab[:, 2].max() == pytest.approx(sl["top_z"]) and abs(sl["top_z"] - 0.0426) < 0.0001
    assert np.allclose(slab[:, :2].min(0), sl["xy_min"]) and np.allclose(slab[:, :2].max(0), sl["xy_max"])
    # plinth pieces: inside the original hull, never inside the tray recess above the floor
    eq = ConvexHull(d["plinth_hull_points"]).equations
    (tx0, ty0), (tx1, ty1) = d["tray_xy"]["min"], d["tray_xy"]["max"]
    for name, Q in d["plinth_pieces"].items():
        assert np.all(Q @ eq[:, :3].T + eq[:, 3] <= 1e-8), name
        up = Q[Q[:, 2] > sl["bottom_z"] + 1e-7]
        inside = (up[:, 0] > tx0 + 1e-7) & (up[:, 0] < tx1 - 1e-7) & (up[:, 1] > ty0 + 1e-7) & (up[:, 1] < ty1 - 1e-7)
        assert not inside.any(), name
    # nothing but the slab is load-bearing over the grid footprint (shrunk 1 mm)
    g0, g1 = np.array(sl["xy_min"]) + 0.001, np.array(sl["xy_max"]) - 0.001
    low = [s for k, s in fl.items() if s.points[:, 2].min() < sl["top_z"] and not k.endswith("/slab")]
    for x in np.linspace(g0[0], g1[0], 9):
        for y in np.linspace(g0[1], g1[1], 7):
            for s in low:
                lo, hi = s.points.min(0), s.points.max(0)
                if lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]:
                    t = SH.hull_top_at(s.points, (x, y))
                    assert t is None or t <= sl["top_z"] + 1e-7, (s.name, x, y, t)


def test_manifest_matches_design(monkeypatch):
    p = os.path.join(REPO, "docs/assets/tray_support/flat_v1/manifest.json")
    if not os.path.exists(p):
        pytest.skip("manifest not generated")
    man = json.load(open(p))
    st0, mp0, _, f = _machine(monkeypatch, "native")
    d = TS.design(st0, mp0 + "/Body")
    assert sorted(man["removed_colliders"]) == sorted(d["removed"])
    assert man["slab"]["top_z"] == pytest.approx(d["slab"]["top_z"]) and man["source_asset"]["modified"] is False
    assert man["source_asset"]["sha256"] == hashlib.sha256(open(f, "rb").read()).hexdigest()


@pytest.mark.parametrize("pose,scale", [((-0.72, -0.036, 0.0), 0.75), ((-0.683, 0.055, -17.8), 0.85), ((0.665, -0.025, 201.9), 0.9)])
def test_flat_v1_cup_support_is_flat_slab_at_spec_height(monkeypatch, pose, scale):
    st, mp, geo, _ = _machine(monkeypatch, "flat_v1", pose)
    from crossbot.datagen import objects as OBJ
    usd = OBJ.asset_block("d00864_cup", "empty", scale)["usd"]
    if not os.path.exists(usd):
        pytest.skip("D00864 derived cache absent")
    cp = geo["machine"]["features"]["cup_place"]
    r = SH.plan_spawn(SH.object_shapes_from_usd(usd), SH.near(SH.collision_shapes(st, mp), cp[:2], 0.09), cp[:2], float(cp[2]))
    assert r["ok"] and r["support_surface"]["class"] == "flat" and [a.split("/")[-1] for a in r["active_supports"]] == ["slab"]
    assert abs(r["legacy_signed_gap_m"]) < 0.0001            # spec drip height now coincides with the support (was -6 mm)


def test_flat_v1_keeps_body_obstacle_for_100(monkeypatch):
    st, mp, geo, _ = _machine(monkeypatch, "flat_v1", (-0.72, -0.036, 0.0))
    from crossbot.datagen import objects as OBJ
    usd = OBJ.asset_block("d00864_cup", "empty", 1.0)["usd"]
    if not os.path.exists(usd):
        pytest.skip("D00864 derived cache absent")
    cp = geo["machine"]["features"]["cup_place"]
    r = SH.plan_spawn(SH.object_shapes_from_usd(usd), SH.near(SH.collision_shapes(st, mp), cp[:2], 0.09), cp[:2], float(cp[2]))
    assert not r["ok"] and r["reason"] == "overlap_at_spawn_pose" and any(o.endswith("part_00/Colliders/Collider_4") for o in r["overlapping"])
