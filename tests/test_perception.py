"""Perception tests: metric geometry, transforms, invalid data, uncertainty, synchronisation, association
(cross-view, ambiguity, per-video track ids), moved/missing objects, freshness, memory contract, live adapter.
All inputs are explicit synthetic fixtures (ray-cast boxes); no SAM 3 weights or simulator needed."""
import json
import os

import numpy as np
import pytest

from crossbot.perception import (CameraIntrinsics, DepthModel, Detection2D, FrameRejected, ObjectAssociator,
                                 PerceptionPipeline, PipelineConfig, RGBDFrame, measure_object)
from crossbot.perception.adapters.ros_live import CameraRig, LiveRGBDAssembler
from crossbot.perception.concepts import concepts_from_task
from crossbot.perception.memory_contract import validate
from crossbot.perception.sync import RGBDPairer, TransformBuffer, check_frame
from crossbot.perception.visibility import OCCLUDED, VISIBLE_CLEAR, visibility

K = CameraIntrinsics(200.0, 200.0, 80.0, 60.0, 160, 120)
DM = DepthModel(min_m=0.195, max_m=6.0, depth_fx_px=200.0)


def look_at(eye, target, up=(0, 0, 1)):
    """Colour optical frame (+Z forward, +Y down) at eye looking at target, in map coordinates."""
    eye, target, up = map(lambda v: np.asarray(v, float), (eye, target, up))
    z = target - eye; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4); T[:3, :3] = np.stack([x, y, z], 1); T[:3, 3] = eye
    return T


def render(T, boxes, K=K, floor=True):
    """Ray-cast axis-aligned boxes (and a floor z=0). Returns depth (z along optical axis), label map (-1 floor/none)."""
    v, u = np.mgrid[0:K.height, 0:K.width]
    d_cam = np.stack([(u - K.cx) / K.fx, (v - K.cy) / K.fy, np.ones_like(u, float)], -1).reshape(-1, 3)
    R, o = T[:3, :3], T[:3, 3]
    d = d_cam @ R.T
    tbest = np.full(len(d), np.inf); lab = np.full(len(d), -1)
    for k, (lo, hi) in enumerate(boxes):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo - o) / d; t2 = (hi - o) / d
        tn = np.nanmax(np.minimum(t1, t2), 1); tf = np.nanmin(np.maximum(t1, t2), 1)
        hit = (tn <= tf) & (tf > 0) & (tn > 0) & (tn < tbest)
        tbest[hit] = tn[hit]; lab[hit] = k
    if floor:
        with np.errstate(divide="ignore", invalid="ignore"):
            tf_ = -o[2] / d[:, 2]
        hit = (tf_ > 0) & (tf_ < tbest)
        tbest[hit] = tf_[hit]; lab[hit] = -2
    z = np.where(np.isfinite(tbest), tbest, 0.0)          # d_cam has unit z -> t equals optical depth
    return z.reshape(K.height, K.width).astype(np.float32), lab.reshape(K.height, K.width)


def frame(T, depth, rgb=None, t=0.0, robot="g1", sensor="head", pose_t=None, sigma=0.0):
    rgb = rgb if rgb is not None else np.full((K.height, K.width, 3), 128, np.uint8)
    return RGBDFrame(robot, sensor, t, "sim", rgb, depth, K, T, t if pose_t is None else pose_t, "world",
                     f"{sensor}_color_optical_frame", t, DM, sigma, {"kind": "test"})


def colored(lab, colors):
    rgb = np.full(lab.shape + (3,), 120, np.uint8)
    for k, c in colors.items():
        rgb[lab == k] = c
    return rgb


def det(mask, concept="cup", score=0.9, ns=None, tid=None):
    ys, xs = np.nonzero(mask)
    return Detection2D(concept, score, (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())), mask, ns, tid, "fixture")


# ----------------------------------------------------------------------------------------------- metric geometry
def test_fronto_parallel_plane_centroid_and_extent():
    z = np.zeros((K.height, K.width), np.float32); z[40:80, 60:100] = 1.2
    m = z > 0
    g = measure_object(z, K, m, np.eye(4), DM, erode_px=0)
    assert g["measured"]
    # pixels 60..99 / 40..79 -> mean u 79.5, v 59.5
    np.testing.assert_allclose(g["centroid"], [(79.5 - 80) * 1.2 / 200, (59.5 - 60) * 1.2 / 200, 1.2], atol=1e-6)
    np.testing.assert_allclose(g["extent"][:2], [39 * 1.2 / 200 * 0.96, 39 * 1.2 / 200 * 0.96], rtol=0.05)


def test_box_in_map_frame_with_offset_and_rotation():
    box = ((0.9, -0.1, 0.0), (1.1, 0.1, 0.30))            # top face centre (1.0, 0, 0.30)
    T = look_at((1.0, 0.0, 1.5), (1.0, 0.001, 0.0))        # straight down from 1.2 m above the top
    depth, lab = render(T, [box])
    g = measure_object(depth, K, lab == 0, T, DM, erode_px=1)
    assert g["measured"] and "mixed_depth_layers" not in g["quality"]
    np.testing.assert_allclose(g["centroid"], [1.0, 0.0, 0.30], atol=0.004)
    # 2-98 percentile + 1 px erosion: extent is a slight underestimate (lower-bound flavour)
    assert 0.17 <= g["extent"][0] <= 0.205 and 0.17 <= g["extent"][1] <= 0.205


def test_oblique_view_matches_and_known_plane_offset():
    box = ((0.9, -0.1, 0.0), (1.1, 0.1, 0.30))
    T = look_at((0.2, -0.6, 1.0), (1.0, 0.0, 0.2))
    depth, lab = render(T, [box])
    g = measure_object(depth, K, lab == 0, T, DM, erode_px=1)
    assert g["measured"]
    # visible-surface centroid lies inside the box and nearer the camera than the volumetric centre
    c = g["centroid"]
    assert 0.88 <= c[0] <= 1.11 and -0.11 <= c[1] <= 0.11 and 0.0 <= c[2] <= 0.31
    assert np.linalg.norm(c - T[:3, 3]) < np.linalg.norm(np.array([1.0, 0, 0.15]) - T[:3, 3])


def test_invalid_depth_and_out_of_range_are_not_measured():
    z = np.zeros((K.height, K.width), np.float32); m = np.zeros_like(z, bool); m[40:80, 60:100] = True
    assert not measure_object(z, K, m, np.eye(4), DM)["measured"]
    z[:] = np.nan
    assert "insufficient_valid_depth" in measure_object(z, K, m, np.eye(4), DM)["quality"]
    z[:] = 0.10                                            # closer than D435i min-Z
    assert not measure_object(z, K, m, np.eye(4), DM)["measured"]
    assert "empty_mask" in measure_object(z, K, np.zeros_like(m), np.eye(4), DM)["quality"]


def test_mask_bleed_into_background_is_rejected_by_robust_depth():
    z = np.full((K.height, K.width), 2.0, np.float32); z[40:80, 60:100] = 0.8
    m = np.zeros_like(z, bool); m[36:84, 56:104] = True     # mask 4 px too large on each side
    g = measure_object(z, K, m, np.eye(4), DM, erode_px=0)
    assert g["centroid"][2] == pytest.approx(0.8, abs=1e-6)
    m2 = np.zeros_like(m); m2[20:100, 60:100] = True        # half background
    g2 = measure_object(z, K, m2, np.eye(4), DM, erode_px=0)
    assert "mixed_depth_layers" in g2["quality"] and g2["centroid"][2] == pytest.approx(0.8, abs=1e-6)


def test_uncertainty_grows_with_range_and_pose_sigma():
    def sig(depth_val, pose=0.0, size=40, key="cov"):
        z = np.zeros((K.height, K.width), np.float32); z[60 - size // 2:60 + size // 2, 80 - size // 2:80 + size // 2] = depth_val
        g = measure_object(z, K, z > 0, np.eye(4), DM, erode_px=0, pose_sigma_m=pose)
        return float(np.sqrt(np.max(np.diag(g[key]))))
    assert sig(2.5) > sig(0.6)   # includes the view-dependence term (same object size in pixels -> larger at range)
    assert sig(1.0, pose=0.02, key="cov_measurement") > 0.019
    assert sig(1.0, size=12, key="cov_measurement") > sig(1.0, size=40, key="cov_measurement")   # fewer points
    assert sig(2.5, key="cov_measurement") > sig(0.6, key="cov_measurement")                     # stereo z^2 noise
    assert DM.sigma_z(np.array([2.0]))[0] == pytest.approx(4 * 0.08 / (200 * 0.05))


def test_border_mask_flags_lower_bound_extent():
    z = np.full((K.height, K.width), 1.0, np.float32); m = np.zeros_like(z, bool); m[0:30, 0:30] = True
    g = measure_object(z, K, m, np.eye(4), DM)
    assert g["extent_lower_bound"] and "mask_touches_image_border" in g["quality"]


# ----------------------------------------------------------------------------------------------- frame checks / sync
def test_frame_rejections():
    T = look_at((0, 0, 1.0), (0.001, 0, 0))
    depth, _ = render(T, [])
    with pytest.raises(FrameRejected):
        check_frame(frame(T, depth, t=1.0, pose_t=1.05))                       # pose not at capture time
    with pytest.raises(FrameRejected):
        check_frame(frame(T, depth[:, :100]))                                   # depth not registered
    bad = T.copy(); bad[:3, :3] *= 1.1
    with pytest.raises(FrameRejected):
        check_frame(frame(bad, depth))
    p = PerceptionPipeline(cfg=PipelineConfig(save_artifacts=False))
    r = p.process(frame(T, depth, t=1.0, pose_t=1.2), ["cup"], detections=[])
    assert r["rejected"] and not r["observations"] and len(p.rejected) == 1


def test_transform_buffer_interpolates_never_extrapolates():
    tb = TransformBuffer(max_gap_s=0.2)
    A = look_at((0, 0, 1), (1, 0, 1)); B = A.copy(); B[:3, 3] += [0.2, 0, 0]
    tb.add("map", "cam", 1.0, A); tb.add("map", "cam", 1.1, B)
    np.testing.assert_allclose(tb.lookup("map", "cam", 1.05)[:3, 3], [0.1, 0, 1], atol=1e-9)
    with pytest.raises(FrameRejected):
        tb.lookup("map", "cam", 1.2)
    tb.add("map", "cam", 2.0, B)
    with pytest.raises(FrameRejected):
        tb.lookup("map", "cam", 1.5)                                            # gap 0.9 s > 0.2 s


def test_rgbd_pairer_pairs_by_stamp_and_drops_stale():
    p = RGBDPairer(slop_s=0.005, horizon_s=0.2)
    assert p.push_color(1.000, "c1") == []
    out = p.push_depth(1.003, "d1")
    assert out and out[0][1] == "c1" and out[0][3] == "d1"
    p.push_color(2.0, "c2"); p.push_depth(2.02, "d2")                          # 20 ms apart -> never paired
    p.push_color(3.0, "c3")
    assert p.stats["paired"] == 1 and p.stats["dropped_color"] + p.stats["dropped_depth"] >= 2


# ----------------------------------------------------------------------------------------------- association
CUP_A = ((0.95, -0.05, 0.0), (1.05, 0.05, 0.12))
CUP_B = ((1.45, 0.45, 0.0), (1.55, 0.55, 0.12))


def observe(p, T, boxes, colors, which, t, robot="g1", sensor="head", ns=None, tid=None, concept="cup"):
    depth, lab = render(T, boxes)
    f = frame(T, depth, colored(lab, colors), t=t, robot=robot, sensor=sensor)
    dets = [det(lab == k, concept, ns=ns, tid=None if tid is None else tid[k]) for k in which if (lab == k).sum() > 50]
    return p.process(f, [concept], detections=dets)


def test_same_object_from_two_robots_and_views_gets_one_entity():
    p = PerceptionPipeline(cfg=PipelineConfig(save_artifacts=False))
    r1 = observe(p, look_at((0.2, -0.5, 1.2), (1.0, 0, 0.06)), [CUP_A], {0: (200, 30, 30)}, [0], 1.0, "g1", "head")
    r2 = observe(p, look_at((1.8, 0.4, 0.9), (1.0, 0, 0.06)), [CUP_A], {0: (200, 30, 30)}, [0], 1.5, "go2", "front")
    a1, a2 = r1["associations"][0], r2["associations"][0]
    assert a1.decision == "new" and a2.decision == "matched" and a1.entity_id == a2.entity_id
    ent = p.assoc.entities[a1.entity_id]
    assert {("g1", "head"), ("go2", "front")} <= ent.observers


def test_per_video_track_ids_are_not_global_ids():
    p = PerceptionPipeline(cfg=PipelineConfig(save_artifacts=False))
    T = look_at((1.2, -1.0, 1.2), (1.2, 0.2, 0.06))
    r1 = observe(p, T, [CUP_A], {0: (200, 30, 30)}, [0], 1.0, ns="sam3video:seqA:cup", tid={0: 1})
    r2 = observe(p, T, [CUP_B], {0: (30, 30, 200)}, [0], 2.0, ns="sam3video:seqB:cup", tid={0: 1})
    assert r1["associations"][0].entity_id != r2["associations"][0].entity_id


def test_ambiguity_explicit_entities():
    """Deterministic version: two remembered cups 4 cm apart, observation exactly between them."""
    from crossbot.perception.association import Entity
    from crossbot.perception.types import ObjectObservation
    a = ObjectAssociator()
    S = np.eye(3) * 0.03 ** 2
    for k, x in enumerate((0.98, 1.02)):
        a.entities[f"e{k}"] = Entity(f"e{k}", "cup", np.array([x, 0, 0.1]), S.copy(), None, 0.0, 0.0)
    o = ObjectObservation("obs_x", "g1", "head", 1.0, "sim", "world", "f", "cup", 0.9, (0, 0, 1, 1), None, None,
                          (1.0, 0.0, 0.1), tuple(map(tuple, S)), (0.1, 0.1, 0.1), False, 100, 100, 100, 1.0, 1.0, (), True)
    r = a.associate(o, None)
    assert r.decision == "unresolved" and r.entity_id is None and {c["entity_id"] for c in r.candidates} == {"e0", "e1"}


def test_missing_only_when_visible_and_moved_detected():
    p = PerceptionPipeline(cfg=PipelineConfig(save_artifacts=False))
    T = look_at((1.2, -1.0, 1.2), (1.2, 0.2, 0.06))
    r = observe(p, T, [CUP_A], {0: (200, 30, 30)}, [0], 1.0)
    eid = r["associations"][0].entity_id
    # occluder between camera and cup: not evidence of absence
    occl = ((0.9, -0.5, 0.0), (1.1, -0.35, 0.6))
    for t in (2.0, 3.0, 4.0):
        observe(p, T, [occl], {0: (90, 90, 90)}, [], t)
    assert p.assoc.entities[eid].status == "active"
    # clear view, cup gone: missing after two clear views
    for t in (5.0, 6.0):
        observe(p, T, [], {}, [], t)
    assert p.assoc.entities[eid].status == "missing"
    # same-looking cup appears 0.7 m away -> moved (old position confirmed empty)
    r = observe(p, T, [CUP_B], {0: (200, 30, 30)}, [0], 7.0)
    a = r["associations"][0]
    assert a.decision == "moved" and a.entity_id == eid
    assert any(e["kind"] == "moved" and e["entity_id"] == eid for e in p.assoc.events)


def test_visibility_classifies_occlusion():
    T = look_at((1.2, -1.0, 1.2), (1.2, 0.2, 0.06))
    occl = ((0.9, -0.5, 0.0), (1.1, -0.35, 0.6))
    d0, _ = render(T, []); d1, _ = render(T, [occl])
    assert visibility(frame(T, d0), (1.0, 0.0, 0.06))["status"] == VISIBLE_CLEAR
    assert visibility(frame(T, d1), (1.0, 0.0, 0.06))["status"] == OCCLUDED


def test_freshness_gating():
    p = PerceptionPipeline(cfg=PipelineConfig(save_artifacts=False))
    observe(p, look_at((0.2, -0.5, 1.2), (1.0, 0, 0.06)), [CUP_A], {0: (200, 30, 30)}, [0], 1.0)
    assert len(p.assoc.query("cup", now_s=10.0)) == 1
    assert p.assoc.query("cup", now_s=1000.0) == []
    assert len(p.assoc.query("cup", now_s=1000.0, include_stale=True)) == 1


def test_artifacts_and_memory_records(tmp_path):
    pytest.importorskip("cv2")
    p = PerceptionPipeline(cfg=PipelineConfig(out_dir=str(tmp_path)))
    r = observe(p, look_at((0.2, -0.5, 1.2), (1.0, 0, 0.06)), [CUP_A], {0: (200, 30, 30)}, [0], 1.0)
    p.flush_entities(2.0)
    assert os.path.exists(os.path.join(r["dir"], "overlay.png")) and os.path.exists(os.path.join(r["dir"], "cloud_00.npz"))
    recs = [json.loads(l) for l in open(tmp_path / "memory_ingest.jsonl")]
    kinds = {x["kind"] for x in recs}
    assert {"observation", "entity", "event"} <= kinds and all(not validate(x) for x in recs)
    o = [x for x in recs if x["kind"] == "observation"][0]
    assert o["point"]["crs"] == "cartesian-3d" and o["units"]["centroid_m"] == "m" and o["map_frame"] == "world"
    cloud = np.load(os.path.join(r["dir"], "cloud_00.npz"))
    assert cloud["xyz_m"].shape[1] == 3 and np.all((cloud["xyz_m"][:, 2] > -0.005) & (cloud["xyz_m"][:, 2] < 0.125))


def test_rgb_only_detection_is_not_measured():
    T = look_at((0.2, -0.5, 1.2), (1.0, 0, 0.06))
    _, lab = render(T, [CUP_A])
    f = frame(T, None)
    p = PerceptionPipeline(cfg=PipelineConfig(save_artifacts=False))
    r = p.process(f, ["cup"], detections=[det(lab == 0)])
    o, a = r["observations"][0], r["associations"][0]
    assert not o.measured and o.centroid_m is None and a.decision == "not_measured" and "rgb_only_no_depth" in o.quality


# ----------------------------------------------------------------------------------------------- live adapter
def test_live_assembler_uses_capture_time_tf_and_rejects():
    seen = []

    def tf(parent, child, t):
        if t > 5:
            raise RuntimeError("extrapolation into the future")
        seen.append(t); T = np.eye(4); T[0, 3] = t; return T
    rig = CameraRig("g1", "head_d435i", "/c", "/d", "/i", "camera_color_optical_frame", "map")
    a = LiveRGBDAssembler(rig, tf, max_out=2)
    rgb = np.zeros((120, 160, 3), np.uint8); dep = np.full((120, 160), 1000, np.uint16)
    a.on_color(1.0, "camera_color_optical_frame", rgb)
    assert a.pop() is None and a.stats["rejected"] == 0
    a.on_depth(1.002, "camera_color_optical_frame", dep)
    assert a.stats["rejected"] == 1                                              # no camera_info yet
    a.on_info(K)
    a.on_color(2.0, "camera_color_optical_frame", rgb); a.on_depth(2.001, "camera_color_optical_frame", dep)
    f = a.pop()
    assert f is not None and f.T_map_optical[0, 3] == 2.0 and seen[-1] == 2.0 and f.depth_m[0, 0] == pytest.approx(1.0)
    check_frame(f, max_depth_dt_s=0.005)
    a.on_color(6.0, "camera_color_optical_frame", rgb); a.on_depth(6.0, "camera_color_optical_frame", dep)
    assert a.pop() is None and "tf" in a.stats["reasons"]
    a.on_depth(7.0, "camera_depth_optical_frame", dep)                          # unaligned depth refused
    assert "depth frame_id" in a.stats["reasons"]
    for t in (8.0, 8.1, 8.2):
        a.tf_lookup = lambda p_, c_, t_: np.eye(4)
        a.on_color(t, "camera_color_optical_frame", rgb); a.on_depth(t, "camera_color_optical_frame", dep)
    assert len(a.out) == 2 and a.stats["dropped_out"] == 1


def test_pilot_adapter_reads_recording_without_truth(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from crossbot.perception.adapters.recordings import iter_pilot_frames
    run = tmp_path / "run"; (run / "frames" / "g1_head_d435i").mkdir(parents=True)
    meta = {"git_head": "x", "cameras": {"g1_head_d435i": {"K": {"color": {"fx": 200, "fy": 200, "cx": 80, "cy": 60}}}}}
    (run / "meta.json").write_text(json.dumps(meta))
    rows = []
    for i in range(3):
        T = look_at((0.1 * i, 0, 1.2), (0.1 * i + 0.001, 0, 0)).tolist()
        cv2.imwrite(str(run / "frames" / "g1_head_d435i" / f"{i:06d}_rgb.png"), np.zeros((120, 160, 3), np.uint8))
        cv2.imwrite(str(run / "frames" / "g1_head_d435i" / f"{i:06d}_aligned.png"), np.full((120, 160), 1200, np.uint16))
        cv2.imwrite(str(run / "frames" / "g1_head_d435i" / f"{i:06d}_truth.png"), np.full((120, 160), 9999, np.uint16))
        rows.append({"cam": "g1_head_d435i", "idx": i, "sim_t": 0.1 * i, "files": {"rgb": f"{i:06d}_rgb.png", "aligned": f"{i:06d}_aligned.png", "truth": f"{i:06d}_truth.png"}, "T_world_optical": T})
    (run / "frames" / "index.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    fr = list(iter_pilot_frames(str(run), "g1_head_d435i"))
    assert len(fr) == 3 and fr[0].robot_id == "g1" and float(fr[1].depth_m.max()) == pytest.approx(1.2)
    assert fr[1].pose_sigma_m == pytest.approx(0.05) and "truth" not in json.dumps(fr[1].source)
    check_frame(fr[1])


def test_concepts_from_task_default_and_vlm():
    assert concepts_from_task("bring coffee")["source"] == "default"

    class V:
        def json(self, prompt, images=None, kind=""):
            return {"concepts": ["Coffee Cup", "serving tray", "go to the door!!", "x" * 80]}
    r = concepts_from_task("bring coffee", V())
    assert r["source"] == "vlm" and r["concepts"][:2] == ["coffee cup", "serving tray"] and all(len(c) <= 40 for c in r["concepts"])


def test_duplicate_entities_from_opposite_views_are_merged_unless_co_observed():
    from crossbot.perception.association import Entity
    a = ObjectAssociator()
    S = np.eye(3) * 0.002 ** 2
    a.entities["e1"] = Entity("e1", "cube", np.array([0.0, 0.0, 0.95]), S.copy(), None, 0.0, 1.0, size_m=0.05)
    a.entities["e2"] = Entity("e2", "cube", np.array([0.024, 0.0, 0.905]), S.copy(), None, 2.0, 3.0, size_m=0.05)
    a.entities["e3"] = Entity("e3", "cube", np.array([0.0, 0.03, 0.95]), S.copy(), None, 2.0, 3.0, size_m=0.05)
    a.note_frame(["e1", "e3"])                     # two cubes seen side by side in one frame: distinct
    ev = a.merge_duplicates(4.0)
    assert [e["merged"] for e in ev] == ["e2"] and set(a.entities) == {"e1", "e3"} and a.resolve("e2") == "e1"
    assert "e2" in a.entities["e1"].merged_from


def test_miss_not_counted_when_a_detection_explains_the_entity():
    p = PerceptionPipeline(cfg=PipelineConfig(save_artifacts=False, merge_duplicates=False))
    T = look_at((1.2, -1.0, 1.2), (1.2, 0.2, 0.06))
    r = observe(p, T, [CUP_A], {0: (200, 30, 30)}, [0], 1.0)
    eid = r["associations"][0].entity_id
    e2 = p.assoc._new_id("cup")
    from crossbot.perception.association import Entity
    p.assoc.entities[e2] = Entity(e2, "cup", p.assoc.entities[eid].centroid + [0.0, 0.0, 0.0], np.eye(3) * 1e-6, None, 0.0, 0.0, size_m=0.1)
    for t in (2.0, 3.0, 4.0):
        observe(p, T, [CUP_A], {0: (200, 30, 30)}, [0], t)
    assert all(e.status != "missing" for e in p.assoc.entities.values())


def test_self_body_filter_rejects_detections_on_the_robot():
    T = look_at((1.2, -1.0, 1.2), (1.2, 0.2, 0.06))
    depth, lab = render(T, [CUP_A])
    f = frame(T, depth)
    hand = np.zeros_like(lab, bool); hand[80:, :] = True
    person_on_hand = np.zeros_like(lab, bool); person_on_hand[90:, 10:60] = True
    p = PerceptionPipeline(cfg=PipelineConfig(save_artifacts=False, self_body_concepts=("robot hand",)))
    r = p.process(f, ["person", "cup", "robot hand"], detections=[det(person_on_hand, "person"), det(lab == 0, "cup"), det(hand, "robot hand")])
    assert [x["concept"] for x in r["self_rejected"]] == ["person"]
    dec = {o.concept: a.decision for o, a in zip(r["observations"], r["associations"])}
    assert dec == {"cup": "new", "robot hand": "self_body"}
    assert all(e.concept == "cup" for e in p.assoc.entities.values())


# ----------------------------------------------------------------------------------------------- memory bridge
class _FakeGraph:
    def __init__(self):
        self.obs, self.views = [], []

    def ingest_observation(self, o, transform=None, entity_type="object"):
        o.validate(); self.obs.append((o, transform)); return {"entity": o.entity_id}

    def ingest_view(self, v, transform=None):
        self.views.append((v, transform)); return {}


def test_memory_bridge_requires_explicit_frame_and_keeps_unresolved_separate():
    pytest.importorskip("crossbot.memory.spatial")
    from crossbot.perception.memory_bridge import ingest_frame_result, to_spatial
    p = PerceptionPipeline(cfg=PipelineConfig(save_artifacts=False))
    T = look_at((0.2, -0.5, 1.2), (1.0, 0, 0.06))
    depth, lab = render(T, [CUP_A]); f = frame(T, depth, colored(lab, {0: (200, 30, 30)}), t=1.0)
    r = p.process(f, ["cup"], detections=[det(lab == 0)])
    g = _FakeGraph()
    T0 = 1_794_460_000.0
    with pytest.raises(FrameRejected):
        ingest_frame_result(g, f, r, p.assoc, clock_offset_s=T0)            # world -> map never assumed
    with pytest.raises(FrameRejected):
        ingest_frame_result(g, f, r, p.assoc, declared_identity=True)       # sim clock never treated as unix time
    out = ingest_frame_result(g, f, r, p.assoc, declared_identity=True, clock_offset_s=T0)
    so, tf = g.obs[0]
    assert out["sent"] == 1 and so.source == "perception" and so.frame_id == "world" and tf.child == "world" and tf.stamp == so.stamp == T0 + 1.0
    assert so.entity_id == r["associations"][0].entity_id and len(so.covariance) == 9 and g.views[0][0].hfov_deg > 0
    o = r["observations"][0]
    assert to_spatial(o, "unresolved", "ent_x", 0.9).entity_id is None
    assert to_spatial(o, "self_body", None, 1.0) is None and to_spatial(o, "not_measured", None, 0) is None


def test_memory_bridge_into_neo4j_test_store():
    """Real MemoryGraph on the disposable Neo4j test container (:7688); skipped when it is not running."""
    env = os.path.expanduser(os.environ.get("CROSSBOT_NEO4J_TEST_ENV", "~/.config/crossbot/neo4j-test.env"))
    if not os.path.exists(env):
        pytest.skip("no Neo4j test credentials")
    import uuid
    from crossbot.memory.graph import MemoryGraph
    from crossbot.memory.store_neo4j import Neo4jStore
    from crossbot.perception.memory_bridge import ingest_frame_result
    s = Neo4jStore.from_env(env)
    if ":7688" not in s.uri:
        pytest.skip("not the disposable test store")
    try:
        s.run("RETURN 1")
    except Exception as e:
        pytest.skip(f"Neo4j test server unreachable: {e}")
    s.ensure_schema()
    ns = f"test:perc{uuid.uuid4().hex[:6]}"
    try:
        g = MemoryGraph(s, ns)
        p = PerceptionPipeline(cfg=PipelineConfig(save_artifacts=False))
        T = look_at((1.2, -1.0, 1.2), (1.2, 0.2, 0.06))
        r = observe(p, T, [CUP_A], {0: (200, 30, 30)}, [0], 1.0)
        depth, lab = render(T, [CUP_A]); f = frame(T, depth, colored(lab, {0: (200, 30, 30)}), t=1.0)
        out = ingest_frame_result(g, f, r, p.assoc, declared_identity=True, clock_offset_s=1_794_460_000.0)
        eid = r["associations"][0].entity_id
        assert out["sent"] == 1 and eid in g.poses
        np.testing.assert_allclose(g.poses[eid].position, r["observations"][0].centroid_m, atol=1e-6)
        g2 = MemoryGraph(s, ns); g2.reload()                                 # reload from Neo4j: persisted
        assert eid in g2.poses
        np.testing.assert_allclose(g2.poses[eid].position, g.poses[eid].position, atol=1e-6)
    finally:
        s.wipe_namespace(ns); s.close()


def test_memory_bridge_forwards_merges_to_memory_merge_api_once():
    pytest.importorskip("crossbot.memory.spatial")
    from crossbot.memory.graph import MemoryGraph
    from crossbot.perception.memory_bridge import forward_merges, frame_transform, to_spatial
    p = PerceptionPipeline(cfg=PipelineConfig(save_artifacts=False))
    T = look_at((0.2, -0.5, 1.2), (1.0, 0, 0.06))
    depth, lab = render(T, [CUP_A]); f = frame(T, depth, colored(lab, {0: (200, 30, 30)}), t=1.0)
    r = p.process(f, ["cup"], detections=[det(lab == 0)])
    o, A = r["observations"][0], r["associations"][0].entity_id
    t0 = 1_794_460_000.0
    tf = frame_transform("world", t0, declared_identity=True)
    g = MemoryGraph(None, "test:bridge")
    g.ingest_observation(to_spatial(o, "new", A, 0.9, stamp=t0), transform=tf)
    st = {}
    p.assoc.events.append({"kind": "merged", "entity_id": A, "merged": "cup_ghost", "d2": 1.0, "appearance": 0.9})
    assert forward_merges(g, p.assoc, st, t0 + 1) == [] and len(st["pending_merges"]) == 1   # memory has no B yet
    g.ingest_observation(to_spatial(o, "new", "cup_ghost", 0.9, stamp=t0 + 2), transform=frame_transform("world", t0 + 2, declared_identity=True))
    assert forward_merges(g, p.assoc, st, t0 + 3) == [f"cup_ghost->{A}"] and st["pending_merges"] == []
    assert g.canonical("cup_ghost") == A and g.poses["cup_ghost"].status == "merged"
    assert any(f.predicate == "same_as" and f.obj == A for f in g.facts_of("cup_ghost", include_incoming=False))
    assert forward_merges(g, p.assoc, st, t0 + 4) == []                                       # forwarded once


def test_memory_bridge_passes_measurement_noise_as_independent_std():
    pytest.importorskip("crossbot.memory.spatial")
    from crossbot.perception.memory_bridge import to_spatial
    p = PerceptionPipeline(cfg=PipelineConfig(save_artifacts=False))
    T = look_at((0.2, -0.5, 1.2), (1.0, 0, 0.06))
    depth, lab = render(T, [CUP_A]); f = frame(T, depth, colored(lab, {0: (200, 30, 30)}), t=1.0)
    o = p.process(f, ["cup"], detections=[det(lab == 0)])["observations"][0]
    so = to_spatial(o, "new", "e", 0.9, stamp=1_794_460_000.0)
    tot = np.sqrt(np.diag(np.asarray(o.covariance_m2).reshape(3, 3)))
    assert so.independent_std is not None and np.allclose(so.independent_std, np.minimum(o.measurement_sigma_m, tot))
    assert all(s <= t + 1e-12 for s, t in zip(so.independent_std, tot)) and max(so.independent_std) < max(tot)
    so.validate()


def test_same_track_jump_faster_than_any_object_is_not_a_move():
    import dataclasses
    from crossbot.perception.association import Entity
    p = PerceptionPipeline(cfg=PipelineConfig(save_artifacts=False))
    T = look_at((0.2, -0.5, 1.2), (1.0, 0, 0.06))
    depth, lab = render(T, [CUP_A]); f = frame(T, depth, colored(lab, {0: (200, 30, 30)}), t=1.0)
    base = p.process(f, ["cup"], detections=[det(lab == 0)])["observations"][0]
    S = np.eye(3) * 1e-4
    a = ObjectAssociator()
    a.entities["e1"] = Entity("e1", "cup", np.array([0.6, 5.8, 0.4]), S.copy(), None, 0.0, 1.0, size_m=0.1, tracks={("v", 2)})

    def ob(pos, t):
        return dataclasses.replace(base, obs_id=f"o{t}", stamp_s=t, map_frame=a.map_frame, centroid_m=tuple(pos),
                                   covariance_m2=tuple(map(tuple, S)), track_namespace="v", local_track_id=2)
    r = a.associate(ob((6.7, 5.85, 0.4), 1.2))            # 6 m in 0.2 s with the same SAM 3 track id: re-identification
    assert r.decision == "new" and a.entities["e1"].status != "moved" and any(e["kind"] == "track_jump" for e in a.events)
    c = ObjectAssociator()
    c.entities["e1"] = Entity("e1", "cup", np.array([0.6, 5.8, 0.4]), S.copy(), None, 0.0, 1.0, size_m=0.1, tracks={("v", 2)})
    assert c.associate(ob((1.4, 5.8, 0.4), 5.7)).decision == "new"   # same track back after 4.7 s out of view: re-id
    b = ObjectAssociator()
    b.entities["e1"] = Entity("e1", "cup", np.array([0.6, 5.8, 0.4]), S.copy(), None, 0.0, 2.8, size_m=0.1, tracks={("v", 2)})
    r2 = b.associate(ob((0.85, 5.8, 0.4), 3.0))           # 0.25 m in 0.2 s, track seen continuously: a plausible move
    assert r2.decision == "moved" and r2.entity_id == "e1" and not any(e["kind"] == "track_jump" for e in b.events)


def test_entity_digest_flags_single_frame_and_provisional_entities():
    from crossbot.perception.artifacts import entity_digest
    d = entity_digest([{"entity_id": "a", "concept": "person", "centroid_m": [1, 2, 0.3], "n_obs": 54, "status": "active"},
                       {"entity_id": "b", "concept": "person", "centroid_m": [1, 2, 0.3], "n_obs": 1, "status": "active"},
                       {"entity_id": "c", "concept": "chair", "centroid_m": [1, 2, 0.3], "n_obs": 9, "status": "provisional"}], memory_namespace="test:x")
    assert [e["reliable"] for e in d["entities"]] == [True, False, False] and d["memory_namespace"] == "test:x"


def test_memory_bridge_sends_people_as_dynamic_person_type():
    pytest.importorskip("crossbot.memory.spatial")
    from crossbot.memory.graph import MemoryGraph
    from crossbot.perception.memory_bridge import entity_type_of, ingest_frame_result
    assert entity_type_of("person") == "person" and entity_type_of("chair") == "object"
    T = look_at((0.2, -0.5, 1.2), (1.0, 0, 0.06))
    depth, lab = render(T, [CUP_A]); f = frame(T, depth, colored(lab, {0: (200, 30, 30)}), t=1.0)
    g = MemoryGraph(None, "test:bridge_person")
    for concept in ("person", "chair"):
        p = PerceptionPipeline(cfg=PipelineConfig(save_artifacts=False))
        r = p.process(f, [concept], detections=[det(lab == 0, concept)])
        ingest_frame_result(g, f, r, p.assoc, declared_identity=True, clock_offset_s=1_794_460_000.0, send_view=False)
    types = {e.label: e.type for e in g.entities.values()}
    assert g.is_dynamic(next(e.id for e in g.entities.values() if e.type == "person"))
    assert sorted(e.type for e in g.entities.values()) == ["object", "person"], types



# ----------------------------------------------------------------------------------------------- continuous service
class _Clock:
    def __init__(self, t=1_794_470_000.0):
        self.t = t

    def __call__(self):
        return self.t


class _Seg:
    """Fixture segmenter: returns the detections queued for the next call, or raises."""
    name = "fixture"

    def __init__(self):
        self.next, self.fail = [], 0

    def segment(self, rgb, concepts):
        if self.fail:
            self.fail -= 1
            raise RuntimeError("CUDA error (fixture)")
        out, self.next = self.next, []
        return [d for d in out if d.concept in concepts]


PERSON_A = ((2.0, -0.2, 0.0), (2.4, 0.2, 1.7))
PERSON_B = ((2.0, 0.8, 0.0), (2.4, 1.2, 1.7))


def _svc(graph=None, **kw):
    from crossbot.perception.live_service import ContinuousPerception, LiveConfig
    clk, seg = _Clock(), _Seg()
    pipe = PerceptionPipeline(segmenter=seg, cfg=PipelineConfig(save_artifacts=False))
    cfg = LiveConfig(concepts=("person",), clock_offset_s=1_794_460_000.0, declared_identity=True, **kw)
    return ContinuousPerception(pipe, graph, cfg, clock=clk), clk, seg


def _person_frame(box, t, eye=(0.0, 0.5, 0.8)):
    T = look_at(eye, (2.2, 0.5, 0.8))
    depth, lab = render(T, [box])
    return frame(T, depth, colored(lab, {0: (40, 160, 200)}), t=t, robot="go2", sensor="front_d435i"), lab


def test_live_service_keeps_only_the_latest_frame_and_respects_the_rate():
    svc, clk, seg = _svc(max_rate_hz=1.0)
    for i in range(5):                                   # 5 frames arrive while SAM 3 is busy
        f, lab = _person_frame(PERSON_A, 1.0 + 0.1 * i)
        svc.offer(f)
    seg.next = [det(lab == 0, "person")]
    rep = svc.step()
    assert rep["stamp_s"] == pytest.approx(1.4) and svc.c["dropped_superseded"] == 4 and svc.c["keyframes"] == 1
    f, lab = _person_frame(PERSON_A, 1.6); svc.offer(f)  # 0.2 s later, same pose: not a keyframe (rate)
    assert svc.step() is None and svc.c["skipped_not_due"] == 1
    f, lab = _person_frame(PERSON_A, 3.0); svc.offer(f)  # static camera, 1.6 s later: not due until revisit_s (3 s)
    assert svc.step() is None
    f, lab = _person_frame(PERSON_A, 4.5); seg.next = [det(lab == 0, "person")]; svc.offer(f)
    assert svc.step()["detections"] == 1                 # revisit after 3.1 s even without camera motion
    f, lab = _person_frame(PERSON_A, 5.6, eye=(0.0, 0.0, 0.8)); seg.next = [det(lab == 0, "person")]; svc.offer(f)
    assert svc.step() is not None                        # camera moved 0.5 m: keyframe after 1.1 s


def test_live_service_pause_stop_and_degraded_health():
    svc, clk, seg = _svc(max_consecutive_errors=2, health_timeout_s=6.0)
    assert svc.healthy()
    svc.control("pause"); f, lab = _person_frame(PERSON_A, 1.0); svc.offer(f)
    assert svc.step() is None and svc.c["dropped_paused"] == 1 and not svc.healthy()
    svc.control("resume")
    seg.fail = 2
    for t in (2.0, 3.5):
        f, lab = _person_frame(PERSON_A, t); svc.offer(f); clk.t += 1.5
        assert "error" in svc.step()
    assert svc.state == "degraded" and not svc.healthy() and "CUDA" in svc.status()["last_error"]
    f, lab = _person_frame(PERSON_A, 5.0); seg.next = [det(lab == 0, "person")]; svc.offer(f)
    assert "error" not in svc.step() and svc.state == "running" and svc.healthy()
    clk.t += 7.0                                         # nothing reached memory for 7 s: unhealthy
    assert not svc.healthy()
    svc.control("stop"); svc.offer(f)
    assert svc.step() is None and svc.state == "stopped"


def test_live_service_moved_person_updates_memory_and_goes_stale():
    pytest.importorskip("crossbot.memory.spatial")
    from crossbot.memory.graph import MemoryGraph
    g = MemoryGraph(None, "test:live")
    svc, clk, seg = _svc(graph=g)
    T0 = 1_794_460_000.0
    f, lab = _person_frame(PERSON_A, 1.0); seg.next = [det(lab == 0, "person")]; svc.offer(f); clk.t = T0 + 1.0
    svc.step()
    pid = next(e for e in g.entities if g.is_dynamic(e))
    a = np.array(g.poses[pid].position)
    f, lab = _person_frame(PERSON_B, 5.0); seg.next = [det(lab == 0, "person")]; svc.offer(f); clk.t = T0 + 5.0
    svc.step()
    f, lab = _person_frame(PERSON_B, 8.5); seg.next = [det(lab == 0, "person")]; svc.offer(f); clk.t = T0 + 8.5
    svc.step()                                            # second clear view of the old place without anyone there
    people = [e for e in g.entities if g.is_dynamic(e) and g.poses[e].status != "merged"]
    pos = {e: np.array(g.poses[e].position) for e in people}
    at_b = [e for e, p in pos.items() if abs(p[1] - 1.0) < 0.25]
    at_a = [e for e, p in pos.items() if abs(p[1] - 0.0) < 0.25]
    assert at_b and all(g.poses[e].status == "confirmed" for e in at_b), {e: g.poses[e].status for e in people}
    # perception cannot tell whether it is the same person, so the old sighting is not deleted: memory marks it
    # last_seen after two clear views of the empty spot (negative evidence), never a confident location
    assert all(g.poses[e].status == "last_seen" for e in at_a), {e: g.poses[e].status for e in people}
    st = svc.status()
    assert st["people"] and all(v["age_s"] is not None for v in st["people"].values())
    clk.t = T0 + 20.0                                     # no observation for 15 s
    svc.step()
    assert all(g.poses[e].status == "last_seen" for e in people)
    assert a[1] < 0.25



def test_compressed_color_and_depth_decoders_roundtrip():
    cv2 = pytest.importorskip("cv2")
    from crossbot.perception.adapters.ros_live import decode_compressed_color, decode_compressed_depth
    rgb = np.zeros((48, 64, 3), np.uint8); rgb[:, :32] = (200, 30, 30)
    ok, jpg = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    out = decode_compressed_color("rgb8; jpeg compressed bgr8", jpg.tobytes())
    assert out.shape == rgb.shape and abs(int(out[10, 10, 0]) - 200) < 8 and abs(int(out[10, 10, 2]) - 30) < 8
    d = (np.arange(48 * 64, dtype=np.uint16).reshape(48, 64) % 5000) + 300
    ok, png = cv2.imencode(".png", d)
    payload = bytes(12) + png.tobytes()                   # compressed_depth_image_transport ConfigHeader + PNG
    assert np.array_equal(decode_compressed_depth("16UC1; compressedDepth png", payload), d)   # lossless, mm
    with pytest.raises(ValueError):
        decode_compressed_depth("32FC1; compressedDepth rvl", payload)



# ----------------------------------------------------------------------------------------------- VLM frontier scoring
def _kf(t=10.0):
    from crossbot.perception.frontier_scoring import Keyframe
    T = look_at((0.0, 0.0, 0.4), (3.0, 0.0, 0.4))           # camera at 0.4 m looking along +x
    return Keyframe(t, np.full((K.height, K.width, 3), 120, np.uint8), T, K.fx, K.fy, K.cx, K.cy, "go2", "front_d435i")


def test_frontier_scorer_projects_scores_and_falls_back():
    pytest.importorskip("cv2")
    import time as _t
    from crossbot.perception.frontier_scoring import FrontierScorer, FrontierScoringConfig
    from crossbot.vlm import ScriptedVLM
    seen = {}

    def h(prompt, images):
        seen["n"] = prompt.count("markers 1..")
        return {"markers": [{"id": 1, "score": 0.9, "blocked": False, "blocked_confidence": 0.1, "reason": "seating"},
                            {"id": 2, "score": 0.1, "blocked": True, "blocked_confidence": 0.95, "reason": "wall"}]}
    s = FrontierScorer(ScriptedVLM({"frontier_scores": h}), FrontierScoringConfig(targets=("person", "table")))
    s.add_keyframe(_kf(10.0))
    fr = [{"key": "ahead", "x": 3.0, "y": 0.2}, {"key": "ahead_right", "x": 3.0, "y": -0.6},
          {"key": "behind", "x": -3.0, "y": 0.0}, {"key": "far", "x": 30.0, "y": 0.0}]
    out = s.score(fr, request_stamp=12.0)
    sc = out["scores"]
    assert sc["behind"]["source"] == "no_view" and sc["far"]["source"] == "no_view"      # behind camera / beyond range
    assert sc["ahead"]["source"] == "vlm" and sc["ahead"]["vlm"] == 0.9 and sc["ahead"]["age_s"] == 2.0
    assert sc["ahead_right"]["blocked"] and sc["ahead_right"]["blocked_confidence"] == 0.95
    assert out["schema"] == "crossbot-perception/frontier-scores-v1" and len(out["images"]) == 0

    def slow(prompt, images):
        _t.sleep(1.0); return {"markers": []}
    s2 = FrontierScorer(ScriptedVLM({"frontier_scores": slow}), FrontierScoringConfig(timeout_s=0.2))
    s2.add_keyframe(_kf(10.0))
    o2 = s2.score(fr[:1], request_stamp=10.5)
    assert o2["scores"]["ahead"]["source"] == "timeout" and o2["scores"]["ahead"]["vlm"] is None and o2["latency_s"] < 0.6
    s3 = FrontierScorer(ScriptedVLM({"frontier_scores": h}), FrontierScoringConfig(max_keyframe_age_s=5.0))
    s3.add_keyframe(_kf(10.0))
    assert s3.score(fr[:1], request_stamp=20.0)["scores"]["ahead"]["source"] == "no_view"   # keyframe too old (sim clock)


def test_frontier_combination_never_prunes_on_blocked_bool_alone():
    from crossbot.perception.frontier_scoring import combine
    assert combine(2.0, None) == 2.0 and combine(2.0, {"source": "timeout", "vlm": None}) == 2.0
    assert combine(2.0, {"source": "vlm", "vlm": 0.9, "age_s": 1.0}) == pytest.approx(2.8)
    assert combine(2.0, {"source": "vlm", "vlm": 0.9, "age_s": 30.0}) == 2.0                 # stale: geometric
    assert combine(2.0, {"source": "vlm", "vlm": 0.0, "blocked": True, "blocked_confidence": 0.5, "age_s": 1}) == pytest.approx(1.0)
    assert combine(2.0, {"source": "vlm", "vlm": 0.0, "blocked": True, "blocked_confidence": 0.9, "age_s": 1}) is None


# ----------------------------------------------------------------------------------------------- per-robot ownership
def test_frontier_scorer_uses_only_the_exploring_robots_own_keyframes():
    pytest.importorskip("cv2")
    from crossbot.perception.frontier_scoring import FrontierScorer, FrontierScoringConfig, Keyframe
    from crossbot.vlm import ScriptedVLM
    s = FrontierScorer(ScriptedVLM({"frontier_scores": lambda p, i: {"markers": [{"id": 1, "score": 0.7}]}}),
                       FrontierScoringConfig(robots=("go2",)))
    from dataclasses import replace
    s.add_keyframe(replace(_kf(10.0), robot="g1", sensor="head_d435i"))      # G1 sees the frontier: not used
    out = s.score([{"key": "ahead", "x": 3.0, "y": 0.2}], request_stamp=11.0)
    assert out["scores"]["ahead"]["source"] == "no_view" and s.stats["foreign_keyframes"] == 1 and out["robot_id"] == "go2"
    s.add_keyframe(_kf(10.0))                                                  # Go2's own view
    out = s.score([{"key": "ahead", "x": 3.0, "y": 0.2}], request_stamp=11.0)
    assert out["scores"]["ahead"]["source"] == "vlm" and out["scores"]["ahead"]["vlm"] == 0.7


def test_live_service_health_is_per_robot():
    svc, clk, seg = _svc(max_consecutive_errors=2, health_timeout_s=6.0)
    f, lab = _person_frame(PERSON_A, 1.0); seg.next = [det(lab == 0, "person")]; svc.offer(f)
    assert "error" not in svc.step()
    seg.fail = 2
    for t in (2.0, 3.5):                                 # the G1 stream fails twice in a row
        from dataclasses import replace as _rep
        fg, _ = _person_frame(PERSON_A, t); fg = _rep(fg, robot_id="g1", sensor_id="head_d435i")
        svc.offer(fg); clk.t += 1.0
        assert "error" in svc.step()
    st = svc.status()
    assert svc.state == "degraded" and not svc.healthy()
    assert st["robots"]["go2"]["healthy"] and not st["robots"]["g1"]["healthy"]   # Go2's agent keeps exploring
    assert st["robots"]["g1"]["errors"] == 2 and st["robots"]["go2"]["keyframes"] == 1
    clk.t += 7.0
    assert not svc.robot_healthy("go2")                  # Go2 stream silent > 6 s: its own agent pauses
    svc.control("pause")
    assert not svc.robot_healthy("go2") and not svc.robot_healthy("g1")
