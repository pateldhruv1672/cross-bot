"""Fail-closed target gate (outlet/button) and panel button identity. Synthetic geometry only; the real-data regression
is tools/perception/eval_validation_v3.py on the v3 capture (docs/assets/perception/v3)."""
from types import SimpleNamespace

import numpy as np
import pytest

from crossbot.perception.types import CameraIntrinsics, RGBDFrame
from crossbot.perception import manip as M
from crossbot.perception.target_gate import GATE_SPECS, gate_target, mask_measures
from crossbot.perception.panel import MAGNIFICA_PANEL, identify_buttons

K = CameraIntrinsics(616.92, 616.92, 424.0, 240.0, 848, 480)


def cam(look_up: bool, z0=1.0):
    """Camera at the origin+z0 looking straight up (optical z = +world z) or down."""
    T = np.eye(4); T[2, 3] = z0
    if not look_up:
        T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    return T


def scene(feature_px=(30, 30), feat_z=0.30, bg_z=0.50, occluder=None, invalid_feature=False, at=(424, 240)):
    z = np.full((480, 848), bg_z, np.float32)
    u0, v0 = at; hw, hh = feature_px[0] // 2, feature_px[1] // 2
    m = np.zeros((480, 848), bool); m[v0 - hh:v0 + hh, u0 - hw:u0 + hw] = True
    z[m] = 0.0 if invalid_feature else feat_z
    if occluder is not None:                                  # nearer surface covering the right part of the feature
        occ = np.zeros_like(m); occ[v0 - hh - 10:v0 + hh + 10, u0 + 2:u0 + hw + 30] = True
        z[occ] = occluder; m = m & ~occ
    return z, m


def frame(T, z):
    return RGBDFrame("xarm_bimanual", "left_wrist", 1.0, "sim", np.zeros((480, 848, 3), np.uint8), z, K, T, 1.0)


def pose(f, m):
    try:
        return M.estimate_pose(f, m, "spout", "surface_point")
    except Exception:
        return None


OUT = GATE_SPECS["outlet"]


def test_small_downward_outlet_seen_from_below_is_accepted():
    f = frame(cam(look_up=True), scene()[0]); m = scene()[1]          # 30 px at 0.30 m ~ 15 mm, faces down
    d = gate_target(f, m, pose(f, m), OUT)
    assert d.accepted, d.reasons


def test_machine_body_sized_mask_is_refused():
    z, m = scene(feature_px=(300, 200))                               # ~ 0.15 m x 0.10 m
    f = frame(cam(look_up=True), z)
    d = gate_target(f, m, pose(f, m), OUT)
    assert not d.accepted and "extent_too_large" in d.reasons


def test_upward_facing_patch_is_not_an_outlet():
    z, m = scene(); f = frame(cam(look_up=False), z)
    d = gate_target(f, m, pose(f, m), OUT)
    assert not d.accepted and "faces_up" in d.reasons


def test_partly_occluded_outlet_is_refused():
    z, m = scene(feature_px=(40, 40), occluder=0.20); f = frame(cam(look_up=True), z)
    d = gate_target(f, m, pose(f, m), OUT)
    assert not d.accepted and "occluded_boundary" in d.reasons


def test_occluder_inside_min_z_invalid_depth_is_refused():
    z, m = scene(invalid_feature=True); f = frame(cam(look_up=True), z)
    d = gate_target(f, m, pose(f, m), OUT)
    assert not d.accepted and {"no_pose", "insufficient_valid_depth"} <= set(d.reasons)


def test_mask_cut_by_image_border_is_refused():
    z, m = scene(at=(16, 240)); f = frame(cam(look_up=True), z)
    d = gate_target(f, m, pose(f, m), OUT)
    assert not d.accepted and "cut_by_image_border" in d.reasons


def test_missing_observation_refuses_never_substitutes():
    z, m = scene(); f = frame(cam(look_up=True), z)
    d = gate_target(f, m, None, OUT)
    assert not d.accepted and "no_pose" in d.reasons and d.to_record()["accepted"] is False


# ------------------------------------------------------------------ panel identity
def btn(p, n=(1.0, 0, 0), s=0.002):
    return SimpleNamespace(position=np.asarray(p, float), surface_normal=tuple(n), sigma_pos_m=np.array([s, s, s]))


ROW_Y = [-0.1214 + 0.0256 * k for k in range(6)]


def row(n=(1.0, 0, 0), x=-0.58, z=1.2237, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return [btn((x, y, z) + rng.normal(0, noise, 3), n) for y in ROW_Y]


def test_full_row_identified_and_off_row_false_positives_rejected():
    obs = row(noise=0.0015) + [btn((-0.52, -0.05, 1.03)), btn((-0.55, 0.02, 0.95), n=(0, 0, 1.0))]   # knob, drip tray
    r = identify_buttons(obs, MAGNIFICA_PANEL)
    assert r.status == "identified", r.reason
    a = dict(r.assignments)
    assert [a[n] for n in MAGNIFICA_PANEL.names_left_to_right] == [0, 1, 2, 3, 4, 5]   # facing +x panel: left = -y
    assert {k for k, _ in r.rejected} == {6, 7} and not r.model_verified


def test_identity_mirrors_with_the_panel_normal():
    r = identify_buttons(row(n=(-1.0, 0, 0)), MAGNIFICA_PANEL)
    assert r.status == "identified" and dict(r.assignments)["power"] == 5


def test_incomplete_row_refuses():
    r = identify_buttons(row()[1:], MAGNIFICA_PANEL)
    assert r.status == "refused" and r.reason == "incomplete_row" and not r.assignments


def test_extra_inline_instance_refuses():
    r = identify_buttons(row() + [btn((-0.58, ROW_Y[-1] + 0.0256, 1.2237))], MAGNIFICA_PANEL)
    assert r.status == "refused" and r.reason == "extra_inline_instance"


def test_duplicate_slot_refuses():
    r = identify_buttons(row() + [btn((-0.58, ROW_Y[2] + 0.004, 1.2237))], MAGNIFICA_PANEL)
    assert r.status == "refused" and r.reason == "duplicate_slot"


def test_two_equally_good_rows_refuse():
    r = identify_buttons(row() + row(z=1.10), MAGNIFICA_PANEL)
    assert r.status == "refused" and r.reason == "ambiguous_row"


def test_uncertain_instances_cannot_complete_a_row():
    obs = row(); obs[3] = btn(obs[3].position, s=0.02)
    r = identify_buttons(obs, MAGNIFICA_PANEL)
    assert r.status == "refused" and (3, "uncertain") in r.rejected


def test_same_cap_detected_twice_is_merged_not_ambiguous():
    obs = row() + [btn((-0.58, ROW_Y[2] + 0.001, 1.2237), s=0.003)]
    r = identify_buttons(obs, MAGNIFICA_PANEL)
    assert r.status == "identified" and (6, "merged_duplicate") in r.rejected


# ------------------------------------------------------------------ real-data regression (v3 capture, real SAM 3 masks)
FIX = __import__("pathlib").Path(__file__).parent / "fixtures" / "perception_v3_regression.npz"


def _real(tag):
    z = np.load(FIX, allow_pickle=False)
    k = z["K"]; Kr = CameraIntrinsics(k[0], k[1], k[2], k[3], int(k[4]), int(k[5]))
    d = z[tag + "_depth_mm"].astype(np.float32) / 1000.0; t = float(z[tag + "_stamp"])
    f = RGBDFrame("xarm_bimanual", "wrist", t, "sim", np.zeros(d.shape + (3,), np.uint8), d, Kr, z[tag + "_T"], t)
    masks = [np.unpackbits(m)[: d.size].reshape(d.shape).astype(bool) for m in z[tag + "_masks"]]
    return z, f, masks, list(z[tag + "_prompts"]), list(z[tag + "_scores"])


@pytest.mark.parametrize("tag", ["spout_body", "spout_rw"])
def test_real_v3_false_spout_is_refused(tag):
    """v3 frame 48 (machine body mask at 0.22 m, handle inside min-Z) and right-wrist frame 0 (unrelated object):
    both were ACCEPTED as spout targets before the gate."""
    z, f, masks, prompts, _ = _real(tag)
    for m, p in zip(masks, prompts):
        d = gate_target(f, m, pose(f, m), OUT)
        assert not d.accepted, (p, d.reasons)


def test_real_v3_buttons_identified_in_panel_order_and_extra_instance_never_named():
    z, f, masks, prompts, scores = _real("buttons")
    keep = []                                              # cross-prompt duplicates are left to the identity merge
    for m in masks:
        try:
            o = M.estimate_pose(f, m, "button", "surface_point")
        except Exception:
            continue
        if gate_target(f, m, o, GATE_SPECS["button"]).accepted:
            keep.append(o)
    r = identify_buttons(keep, MAGNIFICA_PANEL)
    assert r.status == "identified", r.reason
    names, pts = list(z["eval_only_button_names"]), z["eval_only_button_points"]      # scoring only
    for name, k in r.assignments:
        err = np.linalg.norm(pts - keep[k].position, axis=1)
        assert names[int(np.argmin(err))] == name and err.min() < 0.012
