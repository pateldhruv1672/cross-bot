"""crossbot.datagen.lid: grasp choice, pre-grasp correction, recorder contract helpers."""
import numpy as np
import pytest
from crossbot.datagen import lid as L


def test_finger_arc_from_usd_joint_geometry():
    f = L.finger_closure(0.0812); d = L.finger_closure(0.071)
    assert abs(f["theta_deg"] - 5.1) < 0.3 and abs(f["tip_descent_m"] - 0.0030) < 0.0003
    assert abs(d["theta_deg"] - 11.4) < 0.4 and abs(d["tip_descent_m"] - 0.0062) < 0.0004
    assert L.finger_closure(0.089)["tip_descent_m"] == 0.0


def test_choice_is_smallest_taper_with_margins_and_bands_keep_tips_clear():
    r = L.choose_lid_grasp(); d = r["options"]["dome"]; f = r["options"]["flange"]
    assert r["choice"] == "dome" and d["taper_deg"] < f["taper_deg"]
    assert d["lateral_margin_m"] > 0.008 and d["vertical_margin_m"] > 0.003
    lo, hi = d["tip_band_m"]
    assert lo - d["tip_descent_m"] >= L.LID["dome_bottom_z"]                       # tips stay above the ceiling/flange
    assert hi - d["tip_descent_m"] <= L.LID["dome_top_z"] - 0.003 + 1e-12            # >= 3 mm of dome between the pads
    r2 = L.choose_lid_grasp(arm_drop_m=0.0027)                                       # with the round-2 drop allowance
    assert r2["options"]["dome"]["tip_band_m"][0] > lo


def test_lid_tcp_puts_tips_inside_the_band():
    for k in ("dome", "flange"):
        z = L.lid_grasp_tcp_z(0.9, k); band = L.choose_lid_grasp()["options"][k]["tip_band_m"]
        assert band[0] < z + L.TCP_BEYOND_TIP_M - 0.9 < band[1]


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
