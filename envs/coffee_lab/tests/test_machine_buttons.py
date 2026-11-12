"""Coffee machine interaction geometry (face-mounted buttons, spout) and the canonical station setup shared by Isaac,
the planner and the recorder."""
import json, math, os, subprocess, sys
from pathlib import Path
import numpy as np, pytest, yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "envs")); sys.path.insert(0, str(ROOT))
import coffee_station as cs             # noqa: E402

SETUP = json.loads((ROOT / "setup.json").read_text())
LAY = yaml.safe_load((ROOT / "envs/coffee_lab/layout.yaml").read_text())
MACH = next(i for i in LAY["xarm_station"]["items"] if i["id"] == "coffee_machine")


def test_spec_matches_measured_stand_in_mesh():
    g = cs.mesh_geometry(); M = cs.MAGNIFICA; bt = M["buttons"]
    assert abs(M["spout"]["y_from_front"] - g["spout_y_from_front"]) < 1e-3
    assert abs(M["spout"]["z"] - g["spout_z"]) < 1e-3 and abs(M["spout"]["x"] - g["spout_x"]) < 1e-3
    assert abs(M["drip_tray"]["height"] - g["drip_top_z"]) < 1e-3
    assert abs(bt["face_y_from_front"] - g["panel_face_y_from_front"]) < 1e-3
    assert g["panel_z"][0] + bt["radius"] <= bt["z"] <= g["panel_z"][1] - bt["radius"]          # caps inside the strip height
    for x in bt["x"]:
        assert g["panel_x"][0] + bt["radius"] <= x <= g["panel_x"][1] - bt["radius"]            # and inside its width
    xs = sorted(bt["x"]); assert min(np.diff(xs)) >= 2 * bt["radius"] + 0.008                  # >= 8 mm between caps
    assert M["spout"]["z"] - M["drip_tray"]["height"] >= 0.109                                  # max cup height fits


@pytest.mark.parametrize("facing", [0.0, 90.0, -135.0])
def test_buttons_on_vertical_face_with_horizontal_outward_normal(facing):
    f = cs.magnifica_features([0.3, -0.2, 0.9], facing)
    n = np.array(f["button_normal"]); assert abs(n[2]) < 1e-12 and abs(np.linalg.norm(n) - 1) < 1e-12
    assert np.allclose(n[:2], [math.cos(math.radians(facing)), math.sin(math.radians(facing))])
    face = np.array(f["button_face_point"])
    for p in f["buttons"].values():
        p = np.array(p)
        assert abs(np.dot(p - face, n) - cs.MAGNIFICA["buttons"]["cap_height"]) < 1e-9          # outer surface, cap proud of face
        assert abs(p[2] - (0.9 + cs.MAGNIFICA["buttons"]["z"])) < 1e-9                          # all in one horizontal row


def test_proxy_usd_button_joints_push_along_inward_normal(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics, Gf
    import build_coffee_lab as bcl
    st = Usd.Stage.Open(bcl.build(out_dir=tmp_path, proxy=True)["usd"])
    base = f"/World/Props/{MACH['id']}/asset"
    for lab in cs.MAGNIFICA["buttons"]["labels"]:
        j = UsdPhysics.PrismaticJoint(st.GetPrimAtPath(f"{base}/btn_{lab}_joint"))
        q = j.GetLocalRot0Attr().Get()
        axis = Gf.Rotation(Gf.Quatd(q.GetReal(), Gf.Vec3d(q.GetImaginary()))).TransformDir(Gf.Vec3d(0, 0, 1))
        assert np.allclose(list(axis), [0, -1, 0], atol=1e-6)          # joint +Z = machine-local -y = outward face normal
        assert j.GetLowerLimitAttr().Get() < 0 and j.GetUpperLimitAttr().Get() == 0.0


def test_bases_0p90_apart_on_back_edge():
    a, b = (np.array(SETUP["arms"][s]["base_xy"], float) for s in ("left", "right"))
    assert abs(np.linalg.norm(a - b) - 0.90) < 1e-9 and np.linalg.norm(a - b) <= 1.0
    assert a[1] == b[1] and abs(a[1] + 0.068 - SETUP["table"]["size"][1] / 2) < 1e-9


def test_scene_and_planner_read_the_same_setup(tmp_path, monkeypatch):
    """scene.py (Isaac) builds from crossbot.experiments.base_spacing.load_setup, the loader the planner, sampler and
    recorder use, so CROSSBOT_SETUP selects identical content everywhere. (scene.py itself needs Isaac's PhysxSchema, so
    the wiring is checked statically here; the reach check reports scene.SETUP_SOURCE and USD base poses at runtime.)"""
    import ast
    from crossbot.experiments import base_spacing as bs
    tree = ast.parse((ROOT / "scene.py").read_text())
    assigns = [n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t_, "id", "") == "SETUP" for t_ in n.targets)]
    assert len(assigns) == 1 and isinstance(assigns[0].value, ast.Call) and assigns[0].value.func.id == "_load_setup"
    imports = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == "crossbot.experiments.base_spacing"]
    assert any(a.name == "load_setup" for n in imports for a in n.names)
    var = bs.variant_setup(json.loads((ROOT / "setup.json").read_text()), 0.70)
    p = tmp_path / "setup_0p70.json"; p.write_text(json.dumps(var))
    monkeypatch.setenv("CROSSBOT_SETUP", str(p))
    assert bs.load_setup(ROOT)["arms"] == var["arms"] and abs(bs.separation(bs.load_setup(ROOT)) - 0.70) < 1e-9
