import numpy as np
import pytest
from types import SimpleNamespace

from crossbot.perception import outlet as O


def test_crop_upscale_and_uncrop_roundtrip():
    m = np.zeros((480, 848), bool); m[200:230, 400:440] = True
    box = O.roi_crop_box(m)
    assert box[0] <= 400 and box[2] >= 440 and box[1] <= 200 and box[3] >= 230
    rgb = np.zeros((480, 848, 3), np.uint8); rgb[m] = 255
    c, s = O.crop_upscale(rgb, box)
    assert min(c.shape[:2]) >= O.CROP_MIN_SIDE and s > 1
    back = O.uncrop_mask(c[..., 0] > 127, box, s, m.shape)
    assert (back ^ m).sum() <= 0.05 * m.sum()


def frame_looking_horizontally(depth):
    # optical z = +x world, optical y = -z world (image down = world down)
    T = np.eye(4); T[:3, :3] = np.array([[0, 0, 1.0], [-1.0, 0, 0], [0, -1.0, 0]]); T[2, 3] = 1.0
    K = SimpleNamespace(fx=400.0, fy=400.0, cx=424.0, cy=240.0, width=848, height=480)
    return SimpleNamespace(intrinsics=K, depth_m=depth, T_map_optical=T)


def test_tip_is_lowest_compact_cluster():
    H, W = 480, 848; z = np.full((H, W), np.nan, np.float32); roi = np.zeros((H, W), bool)
    roi[150:230, 380:470] = True; z[roi] = 0.30                    # basket body
    roi[230:250, 415:430] = True; z[230:250, 415:430] = 0.30       # spout below the body
    f = frame_looking_horizontally(z)
    m, info = O.tip_mask_from_roi(f, roi)
    assert info["reason"] == "ok" and m.any()
    vs, us = np.nonzero(m)
    assert vs.min() >= 230 and 415 <= us.min() and us.max() < 430  # only spout pixels


def test_tip_refuses_wide_flat_bottom_and_sparse_roi():
    H, W = 480, 848; z = np.full((H, W), np.nan, np.float32); roi = np.zeros((H, W), bool)
    roi[150:250, 200:700] = True; z[roi] = 0.30                    # wide flat bottom edge ~0.37 m wide
    m, info = O.tip_mask_from_roi(frame_looking_horizontally(z), roi)
    assert not m.any() and info["reason"] == "tip_cluster_too_wide"
    roi2 = np.zeros((H, W), bool); roi2[10:12, 10:12] = True
    m2, info2 = O.tip_mask_from_roi(frame_looking_horizontally(z), roi2)
    assert not m2.any() and info2["reason"] == "too_few_roi_points"


def test_candidates_use_only_their_prompts_and_top_roi():
    m = np.zeros((480, 848), bool); m[10:20, 10:20] = True
    dets = [{"concept": "coffee outlet", "score": 0.9, "mask": m}, {"concept": "spout", "score": 0.4, "mask": m},
            {"concept": "portafilter", "score": 0.7, "mask": m}, {"concept": "portafilter", "score": 0.3, "mask": m}]
    assert [d["concept"] for d in O.candidate_masks("C0_base", None, dets)] == ["coffee outlet"]
    assert [d["concept"] for d in O.candidate_masks("C1_prompts", None, dets)] == ["spout"]
    seen = []
    def crop(box):
        seen.append(box); return [{"concept": "nozzle", "score": 0.5, "mask": m}]
    c2 = O.candidate_masks("C2_roi_crop", None, dets, crop)
    assert len(seen) == 1 and c2[0]["source"] == "C2_roi_crop" and c2[0]["roi_box"] == seen[0]
    assert O.candidate_masks("C2_roi_crop", None, dets[:2], crop) == []        # no ROI -> nothing, no fallback
    with pytest.raises(ValueError):
        O.candidate_masks("C9", None, dets)



def _frame_horizontal(depth):
    return frame_looking_horizontally(depth)


def test_twin_tip_pairs_two_tips_and_refuses_singletons_and_ambiguity():
    H, W = 480, 848; z = np.full((H, W), np.nan, np.float32)
    # camera at z=1.0 looking along +x; image right = world -y; depth 0.30 m
    a = np.zeros((H, W), bool); a[230:240, 400:410] = True
    b = np.zeros((H, W), bool); b[230:240, 425:435] = True            # 25 px * 0.30/400 = 18.75 mm apart
    z[a | b] = 0.30
    f = _frame_horizontal(z)
    out = O.twin_tip(f, [{"score": 0.7, "mask": a}, {"score": 0.6, "mask": b}])
    assert len(out) == 1 and 0.012 <= out[0]["twin"]["sep_m"] <= 0.030
    mid = np.asarray(out[0]["position_world"])
    assert mid[0] == pytest.approx(0.30)                                            # 0.30 m in front of the camera
    assert np.allclose(mid, (np.median(O.backproject(f, a)[0], 0) + np.median(O.backproject(f, b)[0], 0)) / 2)
    assert O.twin_tip(f, [{"score": 0.7, "mask": a}]) == []                       # a single tip is refused
    far = np.zeros((H, W), bool); far[230:240, 600:610] = True; z[far] = 0.30   # 150 mm away: not a twin
    assert O.twin_tip(_frame_horizontal(z), [{"score": 0.7, "mask": a}, {"score": 0.6, "mask": far}]) == []
    c = np.zeros((H, W), bool); c[100:110, 425:435] = True; z[c] = 0.30          # second, vertically distant pair member
    d = np.zeros((H, W), bool); d[100:110, 400:410] = True; z[d] = 0.30
    amb = O.twin_tip(_frame_horizontal(z), [{"score": 0.7, "mask": a}, {"score": 0.6, "mask": b},
                                             {"score": 0.65, "mask": c}, {"score": 0.62, "mask": d}])
    assert amb == []                                                              # two disagreeing pairs -> ambiguous


def test_twin_z_offset_is_gravity_only_training_fit():
    assert O.TWIN_Z_OFFSET_M == pytest.approx(-0.0061)
