"""Coffee-lab environment tests (no Isaac needed): layout validity, door semantics, Nav2 map, semantic map, proxy USD.

Run: env -u PYTHONPATH .venv_crossbot/bin/python -m pytest -q -p no:cacheprovider envs/coffee_lab/tests
"""
import json, math, subprocess, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "envs"))
import coffee_layout as cl   # noqa: E402
import export_maps as em     # noqa: E402

LAY = cl.load()


def world_to_cell(x, y, origin, res):
    return int((y - origin[1]) / res), int((x - origin[0]) / res)


def test_footprint_is_22_by_42_ft():
    W, L = LAY["room"]["size"]
    assert abs(W - 22 * 0.3048) < 0.002 and abs(L - 42 * 0.3048) < 0.002


def test_door_push_pull_and_hinge_direction():
    for d in LAY["doors"]:
        g = cl.door_geometry(LAY, d)
        # opening by +max (or -max) about z must move the latch edge toward the swing side
        lo, hi = g["limits_deg"]
        if d["locked"]:
            assert lo == hi == 0.0
            continue
        ang = math.radians(hi if hi > 0 else lo)
        c, s = math.cos(ang), math.sin(ang)
        latch = np.array([c * g["latch_dir"][0] - s * g["latch_dir"][1], s * g["latch_dir"][0] + c * g["latch_dir"][1]])
        assert np.dot(latch, g["swing_dir"]) > 0.9
        assert g["push_from"] == ("outside" if d["swing"] == "in" else "inside")


def test_some_doors_locked_some_open():
    locked = [d["locked"] for d in LAY["doors"]]
    assert any(locked) and not all(locked)


def test_map_doorways_and_walls():
    grid, origin, res = em.rasterize(LAY)
    for d in LAY["doors"]:
        g = cl.door_geometry(LAY, d)
        for lf in g["leaves"]:   # each leaf's part of the opening: free if it can open, occupied if locked/bolted
            c = em._leaf_mid(g, lf, LAY["room"]["wall_thickness"])
            r, k = world_to_cell(c[0], c[1], origin, res)
            assert grid[r, k] == (em.OCC if lf["locked"] else em.FREE), (d["id"], lf["name"])
    # a wall point away from doors is occupied, the room centre is free
    r, k = world_to_cell(3.0, -0.07, origin, res)
    assert grid[r, k] == em.OCC
    r, k = world_to_cell(3.3, 9.0, origin, res)
    assert grid[r, k] == em.FREE


def _reachable(grid, start, robot_radius_cells):
    from collections import deque
    occ = grid == em.OCC
    # inflate obstacles by the robot radius (square kernel, conservative)
    inf = occ.copy()
    for dr in range(-robot_radius_cells, robot_radius_cells + 1):
        for dk in range(-robot_radius_cells, robot_radius_cells + 1):
            inf |= np.roll(np.roll(occ, dr, 0), dk, 1)
    free = (grid == em.FREE) & ~inf
    seen = np.zeros_like(free)
    q = deque([start]); seen[start] = True
    while q:
        r, k = q.popleft()
        for dr, dk in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, kk = r + dr, k + dk
            if 0 <= rr < free.shape[0] and 0 <= kk < free.shape[1] and free[rr, kk] and not seen[rr, kk]:
                seen[rr, kk] = True; q.append((rr, kk))
    return seen, free


def test_g1_can_reach_tray_pickup_and_every_delivery_pose():
    grid, origin, res = em.rasterize(LAY)
    dock = next(d for d in LAY["docks"] if d["robot"] == "g1")
    seen, _ = _reachable(grid, world_to_cell(*dock["pos"], origin, res), robot_radius_cells=6)   # 0.30 m G1 half-width
    pick = LAY["xarm_station"]["serving"]["tray_pickup_robot_pose"]
    assert seen[world_to_cell(pick[0], pick[1], origin, res)]
    for dv in LAY["deliveries"]:
        assert seen[world_to_cell(dv["robot_pose"][0], dv["robot_pose"][1], origin, res)], dv["table"]


def test_go2_can_explore_whole_room_from_dock():
    grid, origin, res = em.rasterize(LAY)
    dock = next(d for d in LAY["docks"] if d["robot"] == "go2")
    seen, free = _reachable(grid, world_to_cell(*dock["pos"], origin, res), robot_radius_cells=4)   # 0.20 m Go2 half-width
    W, L = LAY["room"]["size"]
    yy, xx = np.mgrid[0:grid.shape[0], 0:grid.shape[1]]
    inside = (origin[0] + (xx + 0.5) * res > 0) & (origin[0] + (xx + 0.5) * res < W) & (origin[1] + (yy + 0.5) * res > 0) & (origin[1] + (yy + 0.5) * res < L)
    frac = (seen & inside).sum() / (free & inside).sum()
    assert frac > 0.97, frac


def test_semantic_map_contents(tmp_path):
    grid, origin, res = em.rasterize(LAY)
    sem = em.semantic(LAY, origin, res, grid.shape)
    assert {d["id"] for d in sem["doors"]} == {d["id"] for d in LAY["doors"]}
    assert all(k in sem for k in ("seats", "delivery_tables", "kitchenette", "coffee_machine", "tray_pickup", "docks", "spawns", "people"))
    occ = [s for s in sem["seats"] if s["occupied_by"]]
    assert len(occ) == sum(1 for p in LAY["people"] if p.get("seat"))
    for t in sem["delivery_tables"]:
        assert t["tray_place"] is not None and t["robot_pose"] is not None


def test_exported_files_match_layout(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "tools/envs/export_maps.py"), "--out", str(tmp_path)], check=True, capture_output=True)
    grid, origin, res = em.rasterize(LAY)
    assert np.array_equal(em.read_pgm(tmp_path / "coffee_lab.pgm"), grid)
    committed = ROOT / "envs/coffee_lab/maps/coffee_lab.pgm"
    assert np.array_equal(em.read_pgm(committed), grid), "committed map is stale: run tools/envs/export_maps.py"
    y = (tmp_path / "coffee_lab.yaml").read_text()
    assert "resolution: 0.05" in y and "mode: trinary" in y


def test_proxy_usd_doors_and_physics(tmp_path):
    pxr = pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics
    import build_coffee_lab as bcl
    rep = bcl.build(out_dir=tmp_path, proxy=True)
    st = Usd.Stage.Open(rep["usd"])
    for d in LAY["doors"]:
        g = cl.door_geometry(LAY, d)
        for lf in g["leaves"]:
            name = "Hinge" if len(g["leaves"]) == 1 else f"Hinge_{lf['name']}"
            h = UsdPhysics.RevoluteJoint(st.GetPrimAtPath(f"/World/Doors/{d['id']}/{name}"))
            lo, hi = h.GetLowerLimitAttr().Get(), h.GetUpperLimitAttr().Get()
            assert (lo, hi) == ((0.0, 0.0) if lf["locked"] else lf["limits_deg"]), (d["id"], lf["name"])
        assert st.GetPrimAtPath(f"/World/Doors/{d['id']}").HasAPI(UsdPhysics.ArticulationRootAPI)
        assert st.GetPrimAtPath(f"/World/Doors/{d['id']}").GetCustomDataByKey("crossbot:push_from") in ("inside", "outside")
    scenes = [p for p in st.Traverse() if p.IsA(UsdPhysics.Scene)]
    assert len(scenes) == 1
    assert st.GetPrimAtPath("/World/Room/Floor").HasAPI(UsdPhysics.CollisionAPI)


def test_bolt_catches_lip_only_when_closed():
    import coffee_doors as cd
    from coffee_door_runtime import LatchLogic
    lw = next(x for x in LAY["doors"] if x.get("access"))["leaf_width"]
    clear = cd.BOLT["depth"][0] - cd.NOTCH["lip_depth"]                       # bolt face beyond the lip, door closed
    max_deg = math.degrees(math.asin(clear / lw))
    assert LatchLogic().relatch_deg < max_deg                                   # throwing the bolt never lands it on the lip


def test_double_badge_door_hardware(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics
    import build_coffee_lab as bcl
    d = next(x for x in LAY["doors"] if x.get("access"))
    g = cl.door_geometry(LAY, d)
    act = [lf for lf in g["leaves"] if lf["active"]]
    assert len(g["leaves"]) == 2 and len(act) == 1 and act[0]["name"] == d["active_leaf"]
    # active leaf is LEFT seen from the corridor (looking along +normal_in, left = z x normal_in)
    n = g["normal_in"]; left = np.array([-n[1], n[0]])
    assert np.dot(act[0]["hinge"] - g["centre"], left) > 0
    st = Usd.Stage.Open(bcl.build(out_dir=tmp_path, proxy=True)["usd"])
    root = f"/World/Doors/{d['id']}"
    ap, ip = f"{root}/Panel_{act[0]['name']}", next(f"{root}/Panel_{lf['name']}" for lf in g["leaves"] if not lf["active"])
    for j in ("LeverInJoint", "LeverOutJoint"):
        lj = UsdPhysics.RevoluteJoint(st.GetPrimAtPath(f"{ap}/{j}"))
        assert lj and (lj.GetLowerLimitAttr().Get(), lj.GetUpperLimitAttr().Get()) == (-45.0, 0.0)
    bj = UsdPhysics.PrismaticJoint(st.GetPrimAtPath(f"{ap}/BoltJoint"))
    assert bj and bj.GetLowerLimitAttr().Get() < -0.02 and bj.GetUpperLimitAttr().Get() == 0.0
    assert st.GetPrimAtPath(f"{ap}/CardReader") and st.GetPrimAtPath(f"{ip}/strike_lip")
    for leaf in (ap, ip):   # the badge door has no pull bars or push plates
        names = [p.GetName() for p in Usd.PrimRange(st.GetPrimAtPath(leaf))]
        assert not any(n.startswith(("pull_bar", "push_plate")) for n in names), names
    ihp = UsdPhysics.RevoluteJoint(st.GetPrimAtPath(f"{root}/Hinge_{[lf['name'] for lf in g['leaves'] if not lf['active']][0]}"))
    assert (ihp.GetLowerLimitAttr().Get(), ihp.GetUpperLimitAttr().Get()) == (0.0, 0.0)
    # reader is on the corridor face, 15-20 cm above the lever
    import coffee_doors as cd
    assert 0.15 <= cd.READER_Z - cd.LEVER_Z <= 0.20


def test_latch_logic_badge_and_egress():
    from coffee_door_runtime import LatchLogic
    L = LatchLogic(unlock_seconds=5.0)
    assert not L.update(0.0, 0.0, 0.0, -45.0, None)["bolt_retracted"]          # corridor lever without badge: denied
    assert any(e["event"] == "outside_lever_denied" for e in L.events)
    assert L.update(0.1, 0.0, -45.0, 0.0, None)["bolt_retracted"]               # room lever: free egress
    L.update(0.2, 0.0, 0.0, 0.0, None)
    assert not L.update(0.3, 0.0, 0.0, 0.0, None)["bolt_retracted"]             # closed, released: thrown again
    L.update(1.0, 0.0, 0.0, 0.0, 0.02)                                           # badge within 4 cm
    assert L.update(1.1, 0.0, 0.0, -45.0, 0.5)["bolt_retracted"]                # unlocked: corridor lever works
    st = L.update(1.5, 30.0, 0.0, 0.0, 0.5)
    assert st["bolt_retracted"]                                                  # held back while the door is open
    assert L.update(2.5, 0.5, 0.0, 0.0, 0.5)["bolt_retracted"]                  # still 0.5 deg open: bolt held back
    st = L.update(3.0, 0.1, 0.0, 0.0, 0.5)
    assert not st["bolt_retracted"]                                              # closer brought it back: relatched
    st = L.update(6.5, 0.0, 0.0, -45.0, 0.5)
    assert not st["unlocked"] and not st["bolt_retracted"]                       # 5 s window expired
    assert [e["event"] for e in L.events].count("badge_accepted") == 1


def test_bird_eye_camera_follows_stand():
    import coffee_station as cs
    setup = json.loads((ROOT / "setup.json").read_text())
    sp = cs.stand_pose(setup)
    cam = setup["cameras"]["bird_eye"]
    assert np.allclose(cam["pos"], sp["camera"], atol=1e-3) and np.allclose(cam["look_at"], sp["look_at"], atol=1e-3)
    assert sp["height_above_table"] <= sp["max_height_above_table"]
    assert len(setup["cameras"]) == 3 and {"left_wrist", "right_wrist", "bird_eye"} == set(setup["cameras"])
    # clamp on a table edge, pole clear of the coffee machine footprint
    mach = next(i for i in LAY["xarm_station"]["items"] if i["semantic"] == "coffee_machine")
    dims = LAY["assets"][mach["asset"]]["dims"]
    cx, cy = sp["clamp_xy"]
    assert abs(cx - mach["pos"][0]) > dims[0] / 2 + 0.03 or abs(cy - mach["pos"][1]) > dims[1] / 2 + 0.03


def test_machine_sw_corner_and_buttons(tmp_path):
    """User 2026-11-11 23:55: option A, south-west table area, front rotated 90 deg anticlockwise (faces +x).
    User 2026-11-12 00:50: the exact corner may move so arm A reaches buttons and spout; it stays on the west edge."""
    import coffee_station as cs
    setup = json.loads((ROOT / "setup.json").read_text())
    half_w, half_d = setup["table"]["size"][0] / 2, setup["table"]["size"][1] / 2
    mach = next(i for i in LAY["xarm_station"]["items"] if i["semantic"] == "coffee_machine")
    w, d, _ = LAY["assets"][mach["asset"]]["dims"]
    assert mach["facing"] == 0                                                 # front towards the arms' workspace
    assert -half_w <= mach["pos"][0] - d / 2 <= -half_w + 0.02                # back on the west (left) edge
    assert mach["pos"][1] - w / 2 >= -half_d and mach["pos"][1] <= 0.0        # on the table, south (operator) half
    for s in ("left", "right"):                                                 # base plates flush to the back edge
        assert abs(setup["arms"][s]["base_xy"][1] + 0.068 - half_d) < 1e-6
    pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics
    import build_coffee_lab as bcl
    st = Usd.Stage.Open(bcl.build(out_dir=tmp_path, proxy=True)["usd"])
    base = f"/World/Props/{mach['id']}/asset"
    assert st.GetPrimAtPath(base).HasAPI(UsdPhysics.ArticulationRootAPI)
    assert st.GetPrimAtPath("/World/XArmStation/handover_spot")
    for lab in cs.MAGNIFICA["buttons"]["labels"]:
        j = UsdPhysics.PrismaticJoint(st.GetPrimAtPath(f"{base}/btn_{lab}_joint"))
        assert j and j.GetAxisAttr().Get() == "Z"
        assert j.GetLowerLimitAttr().Get() == pytest.approx(-cs.MAGNIFICA["buttons"]["travel_m"]) and j.GetUpperLimitAttr().Get() == 0.0
    sem = json.loads((cl.ENV_DIR / "maps" / "coffee_lab_semantic.json").read_text())
    assert [b["label"] for b in sem["coffee_machine"]["buttons"]] == cs.MAGNIFICA["buttons"]["labels"]
