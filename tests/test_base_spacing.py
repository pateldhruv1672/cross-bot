"""Base-spacing ablation helpers (issue #27): parameterization, validation, frame mapping, seeds, statistics."""
import copy, json
from pathlib import Path

import numpy as np
import pytest

from crossbot.experiments import base_spacing as B

ROOT = Path(__file__).resolve().parents[1]
SETUP = json.loads((ROOT / "setup.json").read_text())
CFG = B.load_config()


def test_config_levels_respect_user_cap():
    iv = CFG["independent_variable"]
    assert iv["max_allowed"] == 1.0 and max(iv["levels"]) <= 1.0 and iv["reference"] in iv["levels"]
    assert CFG["conditions"]["per_layout_adaptation"]["enabled"] is False and CFG["evaluation"]["approved"] is False


@pytest.mark.parametrize("sep", [0.70, 0.85, 1.00])
def test_variant_moves_only_the_bases(sep):
    v = B.variant_setup(SETUP, sep)
    assert abs(B.separation(v) - sep) < 1e-6
    for side in ("left", "right"):
        a, o = v["arms"][side], SETUP["arms"][side]
        assert a["base_xy"][1] == pytest.approx(o["base_xy"][1]) and a["yaw_deg"] == o["yaw_deg"]
        assert a.get("pedestal_height", 0) == o.get("pedestal_height", 0)
    for k in ("table", "cameras", "home_joints_deg", "bird_eye_stand"):
        assert v.get(k) == SETUP.get(k)
    mid = np.mean([v["arms"][s]["base_xy"][0] for s in ("left", "right")])
    assert mid == pytest.approx(np.mean([SETUP["arms"][s]["base_xy"][0] for s in ("left", "right")]))


def test_variant_rejects_over_cap_and_nonsense():
    for bad in (1.2, 0.0, -0.3):
        with pytest.raises(ValueError):
            B.variant_setup(SETUP, bad)
    skew = copy.deepcopy(SETUP); skew["arms"]["right"]["base_xy"][1] += 0.05
    with pytest.raises(ValueError, match="same y"):
        B.variant_setup(skew, 0.85)


def test_frame_mapping_preserves_pose_relative_to_variant_base():
    v = B.variant_setup(SETUP, 0.70)
    T = np.eye(4); T[:3, 3] = [-0.1, 0.0, 1.0]
    for side in ("left", "right"):
        Tm = B.to_reference_frame(T, side, v, SETUP)
        rel_var = np.linalg.inv(B._base_T(v, side)) @ T
        rel_ref = np.linalg.inv(B._base_T(SETUP, side)) @ Tm
        assert np.allclose(rel_var, rel_ref)
    assert np.allclose(B.to_reference_frame(T, "left", SETUP, SETUP), T)


def _geo(machine=(-0.7105, -0.2855), facing=0.0):
    return {"top": 0.9, "table_size": [1.83, 0.91],
            "machine": {"pos": list(machine), "facing": facing, "dims": [0.279, 0.389, 0.367],
                        "features": {"buttons": {"a": [machine[0] + 0.15, machine[1] + 0.1, 1.29]},
                                     "cup_place": [machine[0] + 0.1, machine[1], 0.95], "spout": [machine[0] + 0.1, machine[1], 1.05]}},
            "tray_nominal": [0.35, -0.15], "handover_spot": [0.0, 0.10]}


def test_screen_flags_reach_and_layout_problems():
    cfg = CFG
    near = B.screen(B.variant_setup(SETUP, 1.00), _geo(), cfg)
    assert near["arm_a"] == "left" and near["layout_valid"]
    assert "button_a" in near["reach"]["left"] and near["reach"]["left"]["button_a"]["required"]
    assert not near["reach"]["right"]["button_a"]["required"] and near["reach"]["right"]["tray"]["required"]
    # moving the machine onto the left base is a layout error, never clipped
    bad = B.screen(B.variant_setup(SETUP, 1.00), _geo(machine=(-0.5, 0.30)), cfg)
    assert not bad["layout_valid"] and any("machine" in p for p in bad["layout_problems"])
    # a far machine makes its buttons out of reach for arm A
    far = B.screen(B.variant_setup(SETUP, 0.70), _geo(machine=(-0.80, -0.40)), cfg)
    assert any(x.startswith(far["arm_a"] + ":button_a") for x in far["required_out_of_reach"]) and not far["screen_pass"]


def test_heldout_seeds_are_deterministic_and_distinct():
    s1, s2 = B.heldout_seeds(CFG), B.heldout_seeds(CFG)
    assert s1 == s2 and len(set(s1)) == len(s1) == CFG["seeds"]["heldout_v1"]["count"]


def test_statistics():
    lo, hi = B.wilson(9, 30)
    assert 0.16 < lo < 0.17 and 0.47 < hi < 0.49
    assert B.wilson(0, 0) == (0.0, 1.0)
    assert B.mcnemar_exact(0, 0) == 1.0 and B.mcnemar_exact(6, 0) == pytest.approx(0.03125)


def test_fingerprint_changes_with_the_station():
    import yaml
    lay = yaml.safe_load((ROOT / "envs/coffee_lab/layout.yaml").read_text())
    f1 = B.station_fingerprint(setup=SETUP, layout=lay)
    lay2 = copy.deepcopy(lay); lay2["xarm_station"]["handover_spot"]["pos"] = [0.01, 0.10]
    assert B.station_fingerprint(setup=SETUP, layout=lay2)["sha256"] != f1["sha256"]
    assert f1["separation_m"] == f"{B.separation(SETUP):.3f}"          # canonical station spacing (0.90 m since #1)


def test_load_setup_honours_override(tmp_path, monkeypatch):
    v = B.variant_setup(SETUP, 0.85); p = tmp_path / "setup.json"; p.write_text(json.dumps(v))
    monkeypatch.setenv("CROSSBOT_SETUP", str(p))
    assert B.separation(B.load_setup()) == pytest.approx(0.85)
    monkeypatch.delenv("CROSSBOT_SETUP")
    assert B.separation(B.load_setup()) == pytest.approx(B.separation(SETUP))   # back to the canonical setup.json


def test_scene_conflicts_flag_objects_on_a_base():
    v = B.variant_setup(SETUP, 0.70)
    lx, ly = v["arms"]["left"]["base_xy"]
    scene = {"objects": [{"id": "cup", "pos": [lx + 0.05, ly, 0.9]}], "fixtures": {"tray": {"pos": [0.35, -0.15, 0.9]}}}
    assert B.scene_conflicts(scene, v, CFG) == ["cup overlaps the left base"]
    scene["objects"][0]["pos"] = [0.0, -0.2, 0.9]
    assert B.scene_conflicts(scene, v, CFG) == []
