"""crossbot.datagen.lid: grasp choice, pre-grasp correction, recorder contract helpers."""
import numpy as np
import pytest
from crossbot.datagen import lid as L


def test_finger_arc_from_usd_joint_geometry():
    f = L.finger_closure(0.0812); d = L.finger_closure(0.071)
    assert abs(f["theta_deg"] - 5.1) < 0.3 and abs(f["tip_descent_m"] - 0.0030) < 0.0003
    assert abs(d["theta_deg"] - 11.4) < 0.4 and abs(d["tip_descent_m"] - 0.0062) < 0.0004
    assert L.finger_closure(0.089)["tip_descent_m"] == 0.0


def test_choice_is_flange_and_band_keeps_tips_off_the_table():
    r = L.choose_lid_grasp(); f = r["options"]["flange"]
    assert r["choice"] == "flange" and f["lateral_margin_m"] > 0.003 and f["vertical_margin_m"] > 0.0005
    lo, hi = f["tip_band_m"]
    assert lo - f["tip_descent_m"] - L.ARM_DROP_WHILE_CLOSING_M >= 0.0005 - 1e-12      # worst case still above the table
    assert hi - f["tip_descent_m"] <= L.LID["flange_top_z"] - 0.002 + 1e-12            # >= 2 mm of flange between the pads
    assert lo > 0.0035                                                                  # lid_v8 (3.5 mm pre-close) is outside


def test_flange_tcp_puts_tips_inside_the_band():
    z = L.flange_grasp_tcp_z(0.9)
    band = L.choose_lid_grasp()["options"]["flange"]["tip_band_m"]
    tip = z + L.TCP_BEYOND_TIP_M - 0.9
    assert band[0] < tip < band[1] and z < 0.9         # TCP below the table top, tips above it


def test_pregrasp_offset_adds_measured_shortfall_and_fails_closed():
    off = L.pregrasp_offset([0.1, 0.2, 1.0], [0.103, 0.198, 0.996])
    assert np.allclose(off, [-0.003, 0.002, 0.004])
    with pytest.raises(ValueError):
        L.pregrasp_offset([0, 0, 1.0], [0, 0, 0.98])
    with pytest.raises(ValueError):
        L.pregrasp_offset([0, 0, 1.0], [0, 0, float("nan")])


def test_grasp_ready_uses_measured_tcp_only():
    band = [0.0015, 0.0051]
    ok = L.grasp_ready([0.1, 0.1, 0.9 + 0.003 - 0.010], [0.1, 0.1, 0.0], 0.9, 0.0025, band)
    assert ok["ok"] and abs(ok["tip_above_lid_base_m"] - 0.003) < 1e-9
    assert not L.grasp_ready([0.1, 0.1, 0.9 + 0.006 - 0.010], [0.1, 0.1, 0.0], 0.9, 0.0025, band)["ok"]  # tips too high
    assert not L.grasp_ready([0.104, 0.1, 0.893], [0.1, 0.1, 0.0], 0.9, 0.0025, band)["ok"]     # 4 mm lateral
    assert not L.grasp_ready([0.1, 0.1, 0.889], [0.1, 0.1, 0.0], 0.9, 0.0025, band)["ok"]       # tips into the table


def test_recorder_contract_values():
    assert L.stage_of("lid_insert") == "lid_pick" and L.stage_of("wait_brew") == "fill" and L.stage_of("carry", "to_tray") == "to_tray"
    assert L.acting_arm_label(None) == "none" and L.acting_arm_label("right") == "right"
    assert L.fill_record(0.5, 126.1) == {"fraction": 0.5, "volume_ml": 126.1, "source": "sim_payload_variant"} and L.fill_record(None, None) is None
    assert L.lid_record("verified_closed", None)["state"] == "verified_closed"
    with pytest.raises(ValueError):
        L.lid_record("staged_on_table", None)
    m = L.serving_manifest(True, {"z_mm": 0.3})
    assert m["lid_verified_after_release"] is True and m["verification"]["method"] not in L.NON_VERIFYING
