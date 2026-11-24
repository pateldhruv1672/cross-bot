"""crossbot.datagen.lid: grasp choice, pre-grasp correction, recorder contract helpers."""
import math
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


def test_time_scaling_brings_v15_like_carry_inside_limits():
    dt = 1 / 60; t = np.arange(0, 0.6, dt)
    x = 0.20 * (1 - np.cos(np.pi * t / 0.6)) / 2                      # 0.2 m in 0.6 s: peak ~0.52 m/s, like lid_v15
    pos = np.c_[x, np.zeros_like(x), np.full_like(x, 1.0)]
    quat = [[math.cos(a / 2), 0, 0, math.sin(a / 2)] for a in np.linspace(0, math.radians(20), len(t))]
    r = L.time_scale_factor(pos, quat, dt)
    lim = L.CARRY_LIMITS
    assert r["s"] > 3 and r["v_scaled"] <= lim["v_max"] + 1e-9 and r["a_scaled"] <= lim["a_max"] + 1e-9 and r["w_scaled_deg"] <= lim["w_max_deg"] + 1e-9
    slow = L.time_scale_factor(pos[::1] * 0.01, [quat[0]] * len(t), dt)
    assert slow["s"] == 1.0                                         # already slow: never sped up


def test_carry_limits_are_inside_the_v15_held_envelope():
    lim = L.CARRY_LIMITS
    assert lim["v_max"] <= 0.46 / 3 + 1e-9 and lim["a_max"] <= 2.5 / 5 + 1e-9 and lim["w_max_deg"] <= 33 / 3 + 1e-9


def test_hold_lead_bound_from_v13():
    assert abs(L.hold_lead_bound(17.0) - 0.01) < 1e-12              # same taper as v13: half its lead
    assert 0.024 < L.hold_lead_bound(L.TAPER_DEG["dome"]) < 0.026
    assert L.LID_HOLD_LEAD == 0.02 and L.LID_HOLD_LEAD > 0.01       # firmer than lid_v15, inside the bound


def test_seat_plane_offset_separates_tilt_from_centring():
    ax = (6.2e-5, -3.365e-4)
    # lid rotated 0.62 deg about a horizontal axis through the seat-plane axis point: origin moves ~1.04 mm, seat point 0
    th = math.radians(0.62); q = [math.cos(th / 2), math.sin(th / 2), 0, 0]; R = L._R(q)
    a = np.array([ax[0], ax[1], L.SEAT_PLANE_Z]); p = a - R @ a                       # keeps the seat point fixed
    r = L.seat_plane_offset([0, 0, 0], [1, 0, 0, 0], p, q)
    assert r["xy_m"] < 1e-9 and abs(r["origin_xy_m"] - L.SEAT_PLANE_Z * math.sin(th)) < 2e-5 and abs(r["tilt_deg"] - 0.62) < 1e-6
    r2 = L.seat_plane_offset([1.0, 2.0, 0.9], [1, 0, 0, 0], [1.0007, 2.0, 0.9], [1, 0, 0, 0])   # pure 0.7 mm shift
    assert abs(r2["xy_m"] - 0.0007) < 1e-9 and abs(r2["origin_xy_m"] - 0.0007) < 1e-9


def test_seat_plane_offset_on_recorded_lid_v16_pose():
    """lid_v16 after 1.5 s (poses from the recorded episode): origin xy 1.48 mm, seat plane 0.19 mm, tilt 0.62 deg."""
    import json
    from pathlib import Path
    f = Path(__file__).resolve().parents[1] / "docs/assets/cup_asset/round5/lid_v16_final_poses.json"
    d = json.loads(f.read_text())
    r = L.seat_plane_offset(d["cup"]["pos"], d["cup"]["quat"], d["lid"]["pos"], d["lid"]["quat"])
    assert abs(r["origin_xy_m"] * 1000 - 1.48) < 0.01 and abs(r["xy_m"] * 1000 - 0.19) < 0.02 and abs(r["tilt_deg"] - 0.62) < 0.01
