"""Manipulation-grade perception (crossbot/perception/manip.py) on a synthetic ray-cast D435i scene: table, mug with
handle, tray, handover disc. Masks come from the renderer's labels as a FIXTURE standing in for SAM 3; depth gets the
D435i stereo noise model. Real SAM 3 + Isaac evaluation: tools/perception/eval_manip.py."""
import math

import numpy as np
import pytest

from crossbot.perception.types import CameraIntrinsics, RGBDFrame, Detection2D, DepthModel
from crossbot.perception import manip as M

K = CameraIntrinsics(616.92, 616.92, 424.0, 240.0, 848, 480)
TABLE = 0.90
MUG = dict(c=(0.10, 0.02), r=0.035, h=0.085, yaw=math.radians(35.0))      # handle along +x of yaw
TRAY = dict(c=(0.36, -0.12), L=0.40, W=0.28, t=0.018, yaw=math.radians(-8.3))
DISC = dict(c=(-0.05, -0.10), r=0.055, t=0.003)


def look_at(eye, target, up=(0, 0, 1)):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye; z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, float)); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4); T[:3, :3] = np.stack([x, y, z], 1); T[:3, 3] = eye
    return T


def _box_hit(o, d, lo, hi):
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - o) / d; t2 = (hi - o) / d
    tmin = np.nanmax(np.minimum(t1, t2), 1); tmax = np.nanmin(np.maximum(t1, t2), 1)
    hit = (tmax >= tmin) & (tmax > 0)
    return np.where(hit, np.where(tmin > 0, tmin, np.inf), np.inf)


def _cyl_hit(o, d, c, r, z0, z1):
    ox, oy = o[:, 0] - c[0], o[:, 1] - c[1]
    a = d[:, 0] ** 2 + d[:, 1] ** 2; b = 2 * (ox * d[:, 0] + oy * d[:, 1]); cc = ox ** 2 + oy ** 2 - r * r
    disc = b * b - 4 * a * cc
    t = np.full(len(o), np.inf)
    ok = disc >= 0
    ts = (-b[ok] - np.sqrt(disc[ok])) / (2 * a[ok])
    zz = o[ok, 2] + ts * d[ok, 2]
    good = (ts > 0) & (zz >= z0) & (zz <= z1)
    idx = np.nonzero(ok)[0][good]; t[idx] = ts[good]
    with np.errstate(divide="ignore", invalid="ignore"):
        tc = (z1 - o[:, 2]) / d[:, 2]
    pc = o + tc[:, None] * d
    cap = (tc > 0) & ((pc[:, 0] - c[0]) ** 2 + (pc[:, 1] - c[1]) ** 2 <= r * r)
    t = np.where(cap & (tc < t), tc, t)
    return t


def _rot_box_hit(o, d, c, yaw, half, z0):
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    ctr = np.array([c[0], c[1], z0 + half[2]])
    ol = (o - ctr) @ Rz; dl = d @ Rz
    return _box_hit(ol, dl, -np.asarray(half), np.asarray(half))


def render(T, mug=True, handle=True, tray=True, disc=True, noise=True, seed=0):
    v, u = np.mgrid[0:K.height, 0:K.width]
    dc = np.stack([(u - K.cx) / K.fx, (v - K.cy) / K.fy, np.ones_like(u, float)], -1).reshape(-1, 3)
    d = dc @ T[:3, :3].T; o = np.repeat(T[None, :3, 3], len(d), 0)
    hits = []
    with np.errstate(divide="ignore", invalid="ignore"):
        tt = (TABLE - o[:, 2]) / d[:, 2]
    hits.append(np.where(tt > 0, tt, np.inf))                                   # 0 table
    hits.append(_cyl_hit(o, d, MUG["c"], MUG["r"], TABLE, TABLE + MUG["h"]) if mug else np.full(len(d), np.inf))   # 1 mug
    if mug and handle:
        hc = (MUG["c"][0] + (MUG["r"] + 0.012) * math.cos(MUG["yaw"]), MUG["c"][1] + (MUG["r"] + 0.012) * math.sin(MUG["yaw"]))
        hits.append(_rot_box_hit(o, d, hc, MUG["yaw"], (0.014, 0.006, 0.025), TABLE + 0.02))   # 2 handle
    else:
        hits.append(np.full(len(d), np.inf))
    hits.append(_rot_box_hit(o, d, TRAY["c"], TRAY["yaw"], (TRAY["L"] / 2, TRAY["W"] / 2, TRAY["t"] / 2), TABLE) if tray else np.full(len(d), np.inf))  # 3
    hits.append(_cyl_hit(o, d, DISC["c"], DISC["r"], TABLE, TABLE + DISC["t"]) if disc else np.full(len(d), np.inf))  # 4
    H = np.stack(hits, 1); lab = np.argmin(H, 1); t = H[np.arange(len(H)), lab]
    z = (t * dc[:, 2]).reshape(K.height, K.width)                               # optical z = t (dc z = 1)
    lab = lab.reshape(K.height, K.width); lab[~np.isfinite(z)] = -1
    if noise:
        rng = np.random.default_rng(seed)
        z = z + rng.normal(0, 1, z.shape) * DepthModel().sigma_z(np.nan_to_num(z, posinf=0))
    z = np.where(np.isfinite(z), z, 0.0).astype(np.float32)
    return z, lab


def frame(T, z, robot="xarm_bimanual", sensor="right_wrist", t=1.0):
    return RGBDFrame(robot, sensor, t, "sim", np.zeros((K.height, K.width, 3), np.uint8), z, K, T, t, map_frame="world",
                     pose_sigma_m=0.002)


def yaw_of(T):
    return math.atan2(T[1, 0], T[0, 0])


def ang(a, b, period=2 * math.pi):
    d = (a - b) % period
    return min(d, period - d)


EYE = (0.05, -0.30, 1.35)


def test_mug_pose_with_visible_handle():
    T = look_at(EYE, (0.12, 0.0, 0.93)); z, lab = render(T)
    o = M.estimate_pose(frame(T, z), (lab == 1) | (lab == 2), "mug")
    err = np.linalg.norm(o.position[:2] - np.array(MUG["c"]))
    assert err < 0.004, err
    assert abs(o.position[2] - (TABLE + MUG["h"])) < 0.006 and abs(o.dims_m[0] - MUG["r"]) < 0.003
    assert o.symmetry == "none" and math.degrees(ang(yaw_of(o.T_np), MUG["yaw"])) < 8
    s = o.sigma_pos_m
    assert np.all(s > 1e-4) and np.all(np.abs(o.position[:2] - MUG["c"]) < 4 * s[:2] + 0.002)
    rim = o.grasp("rim_top")
    assert abs(rim[2, 3] - (TABLE + MUG["h"])) < 0.006 and rim[:3, 2] @ np.array([0, 0, 1.0]) < -0.99


def test_mug_without_visible_handle_reports_free_yaw():
    T = look_at(EYE, (0.12, 0.0, 0.93)); z, lab = render(T, handle=False)
    o = M.estimate_pose(frame(T, z), lab == 1, "mug")
    assert o.symmetry == "yaw" and "handle_not_visible" in o.quality
    assert np.asarray(o.cov6)[5, 5] == pytest.approx(math.pi ** 2)
    assert np.linalg.norm(o.position[:2] - np.array(MUG["c"])) < 0.004


def test_tray_pose_size_and_rim_grasps():
    T = look_at((0.30, -0.45, 1.45), (0.36, -0.12, 0.90)); z, lab = render(T)
    o = M.estimate_pose(frame(T, z, sensor="bird_eye"), lab == 3, "tray")
    assert np.linalg.norm(o.position[:2] - np.array(TRAY["c"])) < 0.006
    assert abs(o.position[2] - (TABLE + TRAY["t"])) < 0.004
    assert math.degrees(ang(yaw_of(o.T_np), TRAY["yaw"], math.pi)) < 1.5
    assert abs(o.dims_m[0] - TRAY["L"]) < 0.012 and abs(o.dims_m[1] - TRAY["W"]) < 0.012
    g = [o.grasp("rim_+x"), o.grasp("rim_-x")]
    assert abs(np.linalg.norm(g[0][:3, 3] - g[1][:3, 3]) - TRAY["L"]) < 0.012
    assert o.symmetry == "yaw180"


def test_handover_disc_and_frame_change():
    T = look_at(EYE, (-0.05, -0.10, 0.90)); z, lab = render(T)
    o = M.estimate_pose(frame(T, z), lab == 4, "handover marker")
    assert np.linalg.norm(o.position[:2] - np.array(DISC["c"])) < 0.004 and o.symmetry == "yaw"
    T_base_world = np.eye(4); T_base_world[:3, 3] = [-0.45, 0.387, -0.90]        # right arm base at (0.45,-0.387,0.9)
    ob = o.in_frame(T_base_world, "right_base")
    assert ob.frame == "right_base" and np.allclose(ob.position, o.position + T_base_world[:3, 3])
    assert np.allclose(np.asarray(ob.cov6), np.asarray(o.cov6))


def test_collision_cloud_excludes_self_and_target():
    T = look_at(EYE, (0.12, 0.0, 0.93)); z, lab = render(T)
    f = frame(T, z)
    full = M.collision_cloud([f], voxel_m=0.01)
    no_mug = M.collision_cloud([f], voxel_m=0.01, exclude_masks={"right_wrist": (lab == 1) | (lab == 2)},
                               exclude_spheres=[((0.36, -0.12, 0.92), 0.08)])
    assert len(full["centres"]) > len(no_mug["centres"]) > 0
    c = no_mug["centres"]
    near_mug = np.linalg.norm(c[:, :2] - np.array(MUG["c"]), axis=1) < MUG["r"] - 0.005
    assert not np.any(near_mug & (c[:, 2] > TABLE + 0.02))
    assert not np.any(np.linalg.norm(c - np.array([0.36, -0.12, 0.92]), axis=1) < 0.075)
    cam = M.curobo_camera_observation(f)
    w, x, y, zq = cam["quaternion_wxyz"]
    R = np.array([[1 - 2 * (y * y + zq * zq), 2 * (x * y - zq * w), 2 * (x * zq + y * w)],
                  [2 * (x * y + zq * w), 1 - 2 * (x * x + zq * zq), 2 * (y * zq - x * w)],
                  [2 * (x * zq - y * w), 2 * (y * zq + x * w), 1 - 2 * (x * x + y * y)]])
    assert np.allclose(R, T[:3, :3], atol=1e-6) and cam["depth_m"].dtype == np.float32


def test_tracking_without_segmentation_during_approach():
    T0 = look_at(EYE, (0.12, 0.0, 0.93)); z0, lab0 = render(T0)
    o0 = M.estimate_pose(frame(T0, z0), (lab0 == 1) | (lab0 == 2), "mug")
    errs = []
    for k, step in enumerate(np.linspace(0.0, 0.25, 6)[1:]):                      # wrist descends toward the mug
        eye = np.array(EYE) + step * (np.array([0.10, 0.30, 1.05]) - np.array(EYE))
        T = look_at(eye, (0.10, 0.02, 0.93)); z, _ = render(T, seed=k + 1)
        o1 = M.track_pose(frame(T, z, t=1.0 + 0.066 * (k + 1)), o0)
        assert o1 is not None
        errs.append(np.linalg.norm(o1.position[:2] - np.array(MUG["c"]))); o0 = o1
    assert max(errs) < 0.005, errs
    T = look_at(EYE, (0.12, 0.0, 0.93)); z, _ = render(T, mug=False, seed=9)  # mug gone: lost, not a phantom pose
    assert M.track_pose(frame(T, z, t=2.0), o0) is None


class _FixtureSeg:
    name = "fixture"

    def __init__(self, masks):
        self.masks = masks

    def segment(self, rgb, concepts):
        return [Detection2D(c, 0.9, (0, 0, 1, 1), self.masks[c]) for c in concepts if c in self.masks]


def test_service_is_per_robot_and_returns_poses():
    T = look_at(EYE, (0.12, 0.0, 0.93)); z, lab = render(T)
    mp = M.ManipPerception("xarm_bimanual", _FixtureSeg({"mug": (lab == 1) | (lab == 2), "handover marker": lab == 4}))
    f = frame(T, z)
    out = mp.detect("mug", [f], now=1.1)
    assert len(out) == 1 and out[0].robot_id == "xarm_bimanual" and out[0].estimator == "cylinder_handle"
    assert mp.detect("mug", [f], now=5.0) == []                                  # stale frame
    with pytest.raises(ValueError):
        mp.detect("mug", [frame(T, z, robot="g1", sensor="head_d435i")])
    assert out[0].frame == "right_wrist_color_optical_frame"
    measured_world = out[0].in_frame(T, "world")
    assert np.linalg.norm(measured_world.position[:2] - np.array(MUG["c"])) < 0.005
    rec = out[0].to_record()
    assert rec["schema"] == "crossbot-perception/pose-v1" and "rim_top" in rec["grasp_frames"]


def test_shared_pose_contract():
    """Contract shared with datagen (perceived-target planning) and the code-as-policy fallback."""
    T = look_at(EYE, (0.12, 0.0, 0.93)); z, lab = render(T, handle=False)
    f = frame(T, z); f.source["calibration_id"] = "sim-nominal"
    rec = M.estimate_pose(f, lab == 1, "mug").to_record()
    assert M.validate_pose_record(rec) == []
    assert rec["calibration_id"] == "sim-nominal" and rec["target_source"] == "perceived"
    assert rec["orientation_measured"] == [True, True, False]          # yaw of a handle-less mug is NOT measured
    bad = dict(rec); bad["cov6"] = np.diag([1e-6] * 6).tolist()
    assert any("unmeasured" in e for e in M.validate_pose_record(bad))  # identity-as-measured orientation is refused
    assert rec["units"]["cov6"]["pos_rot"] == "m*rad" and rec["conventions"]["handedness"] == "right-handed"
    bad = dict(rec); bad["conventions"] = {}
    assert M.validate_pose_record(bad)
    bad = dict(rec); bad["target_source"] = "layout"
    assert M.validate_pose_record(bad)
    tray = M.estimate_pose(frame(T, z), lab == 3, "tray") if (lab == 3).sum() > 200 else None
    if tray is not None:
        assert M.validate_pose_record(tray.to_record()) == []


def test_normal_and_optional_grasp_contract():
    T = look_at(EYE, (-0.05, -0.10, 0.90)); z, lab = render(T)
    o = M.estimate_pose(frame(T,z), lab == 4, "handover marker")
    rec = o.to_record()
    assert rec["axes_frame"] == rec["frame"]
    assert rec["source_frames"][0]["stamp_s"] == 1.0
    assert rec["quality"]["valid_depth_px"] > 60 and rec["quality"]["fitting_residual_m"] >= 0
    assert np.dot(rec["surface_normal"], [0,0,1]) > 0.99
    assert np.asarray(rec["surface_normal_cov"]).shape == (3,3)
    assert "orientation_measured" in rec["grasp_frames"]["place"]
    rec.pop("grasp_frames")
    assert M.validate_pose_record(rec) == []


def test_optical_base_roundtrip_and_stale_tf_rejection():
    import copy
    T = look_at(EYE, (0.12, 0.0, 0.93)); z, lab = render(T)
    f = frame(T,z)
    mp = M.ManipPerception("xarm_bimanual", _FixtureSeg({"mug": (lab == 1) | (lab == 2)}))
    optical = mp.detect("mug", [f], now=1.01)[0]
    # Fixed known base transform, not a latest-TF query.
    Tb = np.eye(4); a = 0.4
    Tb[:3,:3] = [[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]]
    Tb[:3,3] = [0.2,-0.3,0.1]
    base = optical.in_frame(Tb,"right_base")
    back = base.in_frame(np.linalg.inv(Tb),optical.frame)
    assert np.allclose(back.T_np,optical.T_np,atol=1e-8)
    # Rotation covariance may conservatively inflate free axes, but never shrink them.
    assert np.allclose(np.asarray(back.cov6)[:3,:3],np.asarray(optical.cov6)[:3,:3],atol=1e-8)
    assert M.validate_pose_record(base.to_record()) == []
    rec = copy.deepcopy(optical.to_record())
    rec["source_frames"][0]["transform"]["stamp_s"] = 0.5
    assert any("stale" in e for e in M.validate_pose_record(rec))
    f.pose_stamp_s = 0.5
    with pytest.raises(M.FrameRejected):
        M.estimate_pose(f,(lab == 1) | (lab == 2),"mug")


def test_partial_tray_footprint_is_flagged_not_trusted():
    """Shared G1/xArm failure: a tray cut by the image border must not yield a confident biased centre."""
    T = look_at((0.20, -0.20, 1.12), (0.30, -0.12, 0.90)); z, lab = render(T)      # close: tray runs off the image
    o = M.estimate_pose(frame(T, z, sensor="right_wrist"), lab == 3, "tray")
    assert any(q.startswith("truncated_extent") for q in o.quality) and "dims_are_visible_lower_bound" in o.quality
    e = o.position - np.array([TRAY["c"][0], TRAY["c"][1], TABLE + TRAY["t"]])
    C = np.asarray(o.cov6)[:3, :3]
    assert float(e @ np.linalg.solve(C, e)) < 3.0 ** 2 * 3                     # error inside the inflated covariance
    full = M.estimate_pose(frame(look_at((0.30, -0.45, 1.45), (0.36, -0.12, 0.90)), *render(look_at((0.30, -0.45, 1.45), (0.36, -0.12, 0.90)))[:1], sensor="bird_eye"),
                           render(look_at((0.30, -0.45, 1.45), (0.36, -0.12, 0.90)))[1] == 3, "tray")
    assert not any(q.startswith("truncated") for q in full.quality), full.quality


def test_occluded_disc_is_flagged():
    T = look_at(EYE, (-0.05, -0.10, 0.90)); z, lab = render(T)
    occ = lab == 4
    cols = np.nonzero(occ.any(0))[0]; cut = (cols.min() + cols.max()) // 2
    z2 = z.copy(); z2[:, cut:][occ[:, cut:]] = z[:, cut:][occ[:, cut:]] - 0.10      # a nearer occluder over half the disc
    m2 = occ.copy(); m2[:, cut:] = False
    o = M.estimate_pose(frame(T, z2), m2, "handover marker")
    assert "unobservable_centre_xy" in o.quality



def test_planar_fits_survive_a_downward_ransac_normal(monkeypatch):
    """Regression (v3 validation, real SAM 3 masks): when fit_plane returned a downward normal, est_planar_disc flipped
    n but not d and put the handover marker 2d (~1.8 m) below the table while its xy stayed correct."""
    rng = np.random.default_rng(1)
    ang = rng.uniform(0, 2 * np.pi, 800); rad = 0.05 * np.sqrt(rng.uniform(0, 1, 800))
    P = np.c_[0.1 + rad * np.cos(ang), 0.2 + rad * np.sin(ang), np.full(800, 0.902)]
    orig = M.fit_plane
    monkeypatch.setattr(M, "fit_plane", lambda Q, **kw: (lambda n, d, i: (-n if n[2] > 0 else n, -d if n[2] > 0 else d, i))(*orig(Q, **kw)))
    T, info = M.est_planar_disc(P, M.EstimatorConfig())
    assert abs(T[2, 3] - 0.902) < 1e-3 and np.linalg.norm(T[:2, 3] - [0.1, 0.2]) < 5e-3 and T[2, 2] > 0.99
    Tb, ib = M.est_planar_box(P, M.EstimatorConfig())
    assert abs(Tb[2, 3] - 0.902) < 1e-3 and ib["residual"] < 1e-3
