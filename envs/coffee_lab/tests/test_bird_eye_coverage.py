"""Bird-eye framing and arm-A machine distances for the coffee station (pure geometry; Isaac checks are in
tools/envs/check_station_reach.py)."""
import json, math, sys
from pathlib import Path
import numpy as np, yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "envs")); sys.path.insert(0, str(ROOT))
import bird_eye_coverage as bc          # noqa: E402
import coffee_station as cs             # noqa: E402

SETUP = json.loads((ROOT / "setup.json").read_text())
LAY = yaml.safe_load((ROOT / "envs/coffee_lab/layout.yaml").read_text())


def test_intrinsics_are_the_calibrated_profile():
    prof = json.loads((ROOT / "d435i_profile.json").read_text())
    assert math.isclose(bc.KC["fx"], prof["width"] / (2 * math.tan(math.radians(prof["color_hfov_deg"]) / 2)))


def test_bird_eye_sees_whole_tray_and_handover():
    c = bc.coverage(SETUP, LAY)
    assert c["sets"]["tray_corners"] >= 30, c
    assert c["sets"]["handover"] >= 30, c
    # The cup under the spout sits beneath the portafilter/group head (measured on the stand-in mesh) and the buttons are
    # on the vertical front face: neither is visible from above at <=1.0 m stand height; arm A's wrist D435i covers them.
    assert c["stand_in_image_px"] < 0, "stand tubes would appear in the bird-eye image"


def test_stand_within_tarion_height_and_setup_consistent():
    sp = cs.stand_pose(SETUP)
    assert sp["height_above_table"] <= bc.TARION_MAX_HEIGHT_M
    cam = SETUP["cameras"]["bird_eye"]
    assert np.allclose(cam["pos"], sp["camera"], atol=1e-3) and np.allclose(cam["look_at"], sp["look_at"], atol=1e-3)


def test_arm_a_machine_targets_within_0p6m_and_machine_orientation_kept():
    m = next(i for i in LAY["xarm_station"]["items"] if i["id"] == "coffee_machine")
    assert m["facing"] == 0                      # option A: front faces +x (90 deg anticlockwise from the 23:40 pose)
    top = SETUP["table"]["top_height"]
    f = cs.magnifica_features([m["pos"][0], m["pos"][1], top], m["facing"])
    base = np.array(SETUP["arms"]["left"]["base_xy"], float)
    for name, p in [("spout", f["spout"])] + list(f["buttons"].items()):
        assert np.linalg.norm(np.array(p[:2]) - base) <= 0.60, name
    hw = SETUP["table"]["size"][0] / 2
    corners = np.array(f["footprint_corners"])
    assert corners[:, 0].min() >= -hw - 1e-6 and corners[:, 1].min() >= -SETUP["table"]["size"][1] / 2 - 1e-6   # on the table


def test_mugs_clear_of_machine_and_arm_a_cup_path():
    m = next(i for i in LAY["xarm_station"]["items"] if i["id"] == "coffee_machine")
    f = cs.magnifica_features([m["pos"][0], m["pos"][1], SETUP["table"]["top_height"]], m["facing"])
    front_x = f["front_centre"][0]
    for it in LAY["xarm_station"]["items"]:
        if it["id"].startswith("mug_"):
            dx, dy = it["pos"][0] - front_x, it["pos"][1] - f["cup_place"][1]
            assert not (0 <= dx < 0.15 and abs(dy) < 0.12), it["id"] + " blocks the cup -> spout approach"
