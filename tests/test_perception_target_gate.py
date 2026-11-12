"""Fail-closed target gate (outlet/button) and panel button identity. Synthetic geometry only; the real-data regression
is tools/perception/eval_validation_v3.py on the v3 capture (docs/assets/perception/v3)."""
from types import SimpleNamespace

import numpy as np
import pytest

from crossbot.perception.types import CameraIntrinsics, RGBDFrame
from crossbot.perception import manip as M
from crossbot.perception.target_gate import GATE_SPECS, gate_target, mask_measures, actionable_target
from crossbot.perception import panel as PNL
from crossbot.perception.panel import MAGNIFICA_PANEL, identify_buttons, press_target, request_press, PanelModel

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
    assert r.status == "slots_identified", r.reason
    a = dict(r.slots)
    assert [a[f"slot_{k}"] for k in range(6)] == [0, 1, 2, 3, 4, 5]                      # facing +x panel: left = -y
    assert {k for k, _ in r.rejected} == {6, 7} and not r.model_verified
    assert r.semantic == () and r.semantic_status == "unverified_model"                 # no names from an unverified model


def test_identity_mirrors_with_the_panel_normal():
    r = identify_buttons(row(n=(-1.0, 0, 0)), MAGNIFICA_PANEL)
    assert r.status == "slots_identified" and dict(r.slots)["slot_0"] == 5


def test_incomplete_row_refuses():
    r = identify_buttons(row()[1:], MAGNIFICA_PANEL)
    assert r.status == "refused" and r.reason == "incomplete_row" and not r.slots and not r.semantic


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
    assert r.status == "slots_identified" and (6, "merged_duplicate") in r.rejected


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
    assert r.status == "slots_identified", r.reason
    assert r.semantic == () and r.semantic_status == "unverified_model"
    # CIRCULAR check only: the panel order and these eval-only labels come from the same station asset.
    names, pts = list(z["eval_only_button_names"]), z["eval_only_button_points"]
    for slot, k in r.slots:
        err = np.linalg.norm(pts - keep[k].position, axis=1)
        assert names[int(np.argmin(err))] == MAGNIFICA_PANEL.names_left_to_right[int(slot.split("_")[1])] and err.min() < 0.012
    calls = []
    for cmd in MAGNIFICA_PANEL.names_left_to_right:
        d = request_press(cmd, r, keep, calls.append)
        assert not d.actionable and d.T_world_press is None
    assert calls == []                                                                # zero actuation on real data


# ------------------------------------------------------------------ press-target API: fail-closed, zero actuation
def _press_obs():
    obs = row()
    for o in obs:
        T = np.eye(4); T[:3, 3] = o.position
        o.grasp = (lambda T=T: (lambda name: T))()
        o.obs_id = "pose_" + str(id(o))
    return obs


VERIFIED = PanelModel("magnifica_6btn_v1", MAGNIFICA_PANEL.names_left_to_right, pitch_m=0.0256, verified=True,
                      verification="test-only fixture")


def test_unverified_model_never_yields_an_actionable_press_and_actuates_nothing(monkeypatch):
    obs = _press_obs(); r = identify_buttons(obs, MAGNIFICA_PANEL); calls = []
    for enabled in (False, True):
        monkeypatch.setattr(PNL, "PRESS_READINESS_ENABLED", enabled)
        for cmd in MAGNIFICA_PANEL.names_left_to_right:
            d = request_press(cmd, r, obs, calls.append, MAGNIFICA_PANEL)
            assert not d.actionable
            assert d.reason == ("panel_model_unverified" if enabled else "press_readiness_off_pending_held_out_true_visible_capture")
    assert calls == []


def test_readiness_off_blocks_even_a_verified_model():
    obs = _press_obs(); r = identify_buttons(obs, VERIFIED); calls = []
    assert r.semantic_status == "verified" and dict(r.semantic)["power"] == 0
    d = request_press("one_cup", r, obs, calls.append, VERIFIED)
    assert not d.actionable and d.reason.startswith("press_readiness_off") and calls == []


def test_verified_flag_without_evidence_and_mismatched_identity_refuse(monkeypatch):
    monkeypatch.setattr(PNL, "PRESS_READINESS_ENABLED", True)
    obs = _press_obs()
    bare = PanelModel("magnifica_6btn_v1", MAGNIFICA_PANEL.names_left_to_right, pitch_m=0.0256, verified=True)
    r = identify_buttons(obs, bare)
    assert r.semantic == () and press_target("one_cup", r, obs, bare).reason == "panel_model_unverified"
    r_unv = identify_buttons(obs, MAGNIFICA_PANEL)             # identity from the unverified model, press via a verified one
    assert press_target("one_cup", r_unv, obs, VERIFIED).reason == "semantic_identity_not_verified"
    rv = identify_buttons(obs, VERIFIED)
    assert press_target("espresso", rv, obs, VERIFIED).reason == "unknown_or_ambiguous_command"


def test_only_verified_model_with_readiness_on_reaches_execute_once(monkeypatch):
    """Shows the API is not a constant refusal: needs BOTH a reviewed readiness change and real-machine verification."""
    monkeypatch.setattr(PNL, "PRESS_READINESS_ENABLED", True)
    obs = _press_obs(); r = identify_buttons(obs, VERIFIED); calls = []
    d = request_press("two_cups", r, obs, calls.append, VERIFIED)
    assert d.actionable and len(calls) == 1 and np.allclose(np.asarray(d.T_world_press)[:3, 3], obs[2].position)
    assert PNL.PRESS_READINESS_ENABLED is True                 # (monkeypatched; module default asserted below)


def test_module_defaults_keep_actuation_off():
    assert PNL.PRESS_READINESS_ENABLED is False and PNL.MAGNIFICA_PANEL.verified is False   # monkeypatch undone per test
    from crossbot.perception import target_gate as TG
    assert TG.TARGET_READINESS == {"outlet": False, "button": False}


def test_small_sideways_patch_passes_evidence_gate_but_is_not_an_actionable_outlet():
    """Documented ambiguity: the gate checks evidence quality, not outlet identity."""
    T = np.eye(4); T[:3, :3] = np.array([[0, 0, 1.0], [-1.0, 0, 0], [0, -1.0, 0]]); T[2, 3] = 1.0   # looks along +x
    z, m = scene(); f = frame(T, z)
    d = gate_target(f, m, pose(f, m), OUT)
    assert d.accepted, d.reasons                                # a knob/handle end seen sideways would pass too
    ok, why = actionable_target(d)
    assert not ok and why == "readiness_off_evidence_gate_only_not_identity"
