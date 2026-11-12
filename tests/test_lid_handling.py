"""crossbot.datagen.lid: grasp choice, pre-grasp correction, recorder contract helpers."""
import numpy as np
import pytest
from crossbot.datagen import lid as L


def test_choice_is_flange_with_positive_margins_and_robust_to_arc_assumption():
    for arc in (4.0, 8.0, 12.0):
        r = L.choose_lid_grasp(tip_arc_mm_per_g=arc)
        assert r["choice"] == "flange", (arc, r)
        f = r["options"]["flange"]
        assert f["lateral_margin_m"] > 0.003 and f["vertical_margin_m"] > 0.001 and f["g"] < r["options"]["dome"]["g"]


def test_g_estimate_matches_measured_points():
    assert abs(L.g_at_width(0.089)) < 1e-12 and abs(L.g_at_width(0.071) - 0.455) < 1e-12
    assert 0.17 < L.g_at_width(0.0812) < 0.21          # v3/v4 stalls at g 0.14-0.23 = flange contact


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
