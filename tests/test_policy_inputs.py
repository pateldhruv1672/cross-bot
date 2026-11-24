"""S3/S4/S5 policy-input conditions (crossbot/datasets/policy_inputs.py): numpy-only invariants, plus a real
LeRobot round trip of every condition when LeRobot >= 0.7 is installed."""
import json
from pathlib import Path
import numpy as np
import pytest
from crossbot.hal.episode import EpisodeWriter
from crossbot.datasets import lerobot_export as lx
from crossbot.datasets import policy_inputs as PI

FIX = json.loads((Path(__file__).parent / "data" / "strategy_policy" / "press_rows.json").read_text())
RNG = np.random.default_rng(7)


def _rand_T(rng, scale=0.3):
    return PI.T_from(rng.normal(size=3) * scale, PI.rotvec_to_R(rng.normal(size=3)))


# ------------------------------------------------------------------ SO(3)/SE(3)
def test_rotvec_round_trip_including_small_and_near_pi():
    vs = [np.zeros(3), np.array([1e-10, 0, 0]), np.array([0, 1e-6, -2e-6])] + [RNG.normal(size=3) for _ in range(200)]
    for th in (np.pi - 1e-6, np.pi - 1e-3, 3.0):
        a = RNG.normal(size=3); vs.append(a / np.linalg.norm(a) * th)
    for v in vs:
        v = v if np.linalg.norm(v) < np.pi else v / np.linalg.norm(v) * (np.linalg.norm(v) % np.pi)
        R = PI.rotvec_to_R(v)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12) and np.isclose(np.linalg.det(R), 1)
        assert np.allclose(PI.rotvec_to_R(PI.R_to_rotvec(R)), R, atol=1e-10)


def test_quat_and_rot6d_round_trip():
    for _ in range(100):
        R = PI.rotvec_to_R(RNG.normal(size=3))
        assert np.allclose(PI.quat_wxyz_to_R(PI.R_to_quat_wxyz(R)), R, atol=1e-12)
        assert np.allclose(PI.rot6d_to_R(PI.rot6d(R)), R, atol=1e-12)


def test_gripper_frame_delta_exact_inverse():
    for _ in range(500):
        Tc, Tt = _rand_T(RNG), _rand_T(RNG)
        d = PI.delta_in_current_frame(Tc, Tt)
        assert np.allclose(PI.compose_delta(Tc, d), Tt, atol=1e-12)
    # frame semantics: a pure +z delta moves along the CURRENT tool z axis
    Tc = _rand_T(RNG)
    assert np.allclose(PI.compose_delta(Tc, [0, 0, 0.05, 0, 0, 0])[:3, 3], Tc[:3, 3] + 0.05 * Tc[:3, 2])


def test_delta_is_base_independent():
    Tc, Tt, B = _rand_T(RNG), _rand_T(RNG), _rand_T(RNG)
    assert np.allclose(PI.delta_in_current_frame(Tc, Tt), PI.delta_in_current_frame(B @ Tc, B @ Tt), atol=1e-12)


# ------------------------------------------------------------------ kinematics
def test_fk_matches_recorded_tcp_up_to_constant_base():
    """FK(link_base->link_tcp) of the cuRobo URDF reproduces the recorded Isaac TCP (w,x,y,z quaternion) up to one
    constant transform per arm, across four recorded poses."""
    kin = PI.kinematics()
    for arm in PI.ARMS:
        Tb = [PI.tcp_pose(r[arm]) @ PI.T_inv(kin.fk(r[arm]["q"])) for r in FIX["rows"]]
        for T in Tb[1:]:
            assert np.linalg.norm(T[:3, 3] - Tb[0][:3, 3]) < 5e-5
            assert np.linalg.norm(PI.R_to_rotvec(Tb[0][:3, :3].T @ T[:3, :3])) < np.radians(0.1)


def test_jacobian_matches_finite_differences():
    kin = PI.kinematics(); q = np.array(FIX["rows"][1]["left"]["q"])
    T0, J = kin.jacobian(q); eps = 1e-6
    for i in range(7):
        dq = np.zeros(7); dq[i] = eps; T1 = kin.fk(q + dq)
        lin = (T1[:3, 3] - T0[:3, 3]) / eps; ang = PI.R_to_rotvec(T1[:3, :3] @ T0[:3, :3].T) / eps
        assert np.allclose(J[:3, i], lin, atol=1e-5) and np.allclose(J[3:, i], ang, atol=1e-5)


def test_ik_recovers_commanded_pose_from_gripper_frame_action():
    kin = PI.kinematics()
    for r in FIX["rows"]:
        for arm in PI.ARMS:
            s = r[arm]; row = {"arms": {a: r[a] for a in PI.ARMS}, "action": {a: {"q": r[a]["action_q"], "gripper": r[a]["action_gripper"]} for a in PI.ARMS}}
            a7 = PI.gripper_frame_values(row, kin)["action"][7 * PI.ARMS.index(arm):][:7].astype(float)
            q, g, info = PI.joint_targets_from_gripper_frame(s["q"], a7, kin)
            assert info["pos_err_m"] < 1e-5 and info["rot_err_rad"] < 1e-4, info     # float32 action storage limits this
            assert g == pytest.approx(r[arm]["action_gripper"], abs=1e-6)


def test_gripper_frame_values_shapes_and_mask():
    r = FIX["rows"][2]
    row = {"arms": {a: r[a] for a in PI.ARMS}, "action": {"left": {"q": r["left"]["action_q"], "gripper": 1.0}}}
    v = PI.gripper_frame_values(row)
    assert v["observation.state"].shape == (20,) and v["action"].shape == (14,)
    assert np.isnan(v["action"][7:]).all() and np.isfinite(v["action"][:7]).all()      # missing right action -> NaN
    st, act = PI.gripper_frame_names()
    assert len(st) == 20 and len(act) == 14
    assert PI.gripper_frame_action_mask(["right"]).tolist() == [0] * 7 + [1] * 7


# ------------------------------------------------------------------ pointmap
def _K(w=64, h=48, f=60.0):
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def test_backproject_matches_repo_pointcloud_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("pointcloud", PI.REPO / "pointcloud.py"); pointcloud = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pointcloud)
    d = RNG.integers(200, 2400, (48, 64)).astype(np.uint16)
    K = _K(); a, va = PI.backproject(d, K, d_min=0.0, d_max=1e9)
    b, vb = pointcloud.pointmap(d, {"fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2]})
    assert np.allclose(a, b, atol=1e-6) and (va == vb).all()


def test_eef_pointmap_plane_in_eef_frame():
    """Fronto-parallel wall 1 m in front of the camera; the EEF sits 0.1 m behind the camera on its optical axis,
    rotated 90 deg about z. Every valid point must be at EEF-frame z = 1.1 and match the analytic transform."""
    K = _K(); d = np.full((48, 64), 1000, np.uint16); d[0, 0] = 0; d[1, 1] = 100      # invalid: no return, too close
    T_cam = _rand_T(RNG)
    T_eef = T_cam @ PI.T_from([0, 0, -0.1], PI.rotvec_to_R([0, 0, np.pi / 2]))
    p, v = PI.eef_pointmap(d, K, T_cam, T_eef)
    assert not v[0, 0] and not v[1, 1] and np.isnan(p[0, 0]).all() and v.sum() == 48 * 64 - 2
    assert np.allclose(p[v][:, 2], 1.1, atol=1e-6)
    xyz, _ = PI.backproject(d, K)
    ref = (PI.T_inv(T_eef) @ T_cam @ np.c_[xyz[v], np.ones(v.sum())].T).T[:, :3]
    assert np.allclose(p[v], ref, atol=1e-5)


def test_pointmap_encoding_bounds_and_invalid():
    R = PI.POINTMAP["range_m"]
    c = np.concatenate([RNG.uniform(-R, R, (20000, 3)), [[0, 0, 0], [R, -R, 1e-4], [0.01, -0.01, 0.05]]])[:, None, :]
    v = np.ones(c.shape[:2], bool); v[5] = False
    e = PI.encode_pointmap(c, v); dp, dv = PI.decode_pointmap(e)
    assert e.dtype == np.uint8 and (e[v] >= 1).all() and (e[~v] == 0).all() and (dv == v).all()
    assert (np.abs(dp[v] - c[v]) <= PI.quantization_bound(c[v])).all()
    assert PI.quantization_bound(np.array([0.05]))[0] < 0.0045          # ~4.3 mm at 5 cm from the TCP
    big = np.array([[[5.0, -5.0, 0.0]]]); assert (PI.decode_pointmap(PI.encode_pointmap(big, np.ones((1, 1), bool)))[0] == [[[R, -R, 0]]]).all()


def test_eef_pointmap_from_item_loader_option():
    K = _K(); d = np.full((48, 64), 800, np.uint16); T_cam = _rand_T(RNG); T_eef = _rand_T(RNG)
    q = PI.R_to_quat_wxyz(T_eef[:3, :3])
    ee = np.r_[np.zeros(7), T_eef[:3, 3], q].astype(np.float64)
    item = {"observation.images.bird_eye_depth_aligned": d[None], "camera.bird_eye.K_color": K.ravel(),
            "camera.bird_eye.T_world_color": T_cam.ravel(), "aux.ee_pose_world": ee}
    p, v = PI.eef_pointmap_from_item(item, "bird_eye", "right")
    p2, v2 = PI.eef_pointmap(d, K, T_cam, T_eef)
    assert (v == v2).all() and np.allclose(p[v], p2[v2], atol=1e-6)


# ------------------------------------------------------------------ masks
def test_apply_mask_dilation_and_fraction():
    rgb = np.full((40, 60, 3), 200, np.uint8); m = np.zeros((40, 60), bool); m[20, 30] = True
    out, frac = PI.apply_mask(rgb, m, k=3)
    assert (out[19:22, 29:32] == 0).all() and out[18, 30].tolist() == [200] * 3 and frac == pytest.approx(9 / 2400)
    out0, f0 = PI.apply_mask(rgb, m, k=0)
    assert f0 == pytest.approx(1 / 2400) and (out0[20, 30] == 0).all() and (rgb == 200).all()   # input untouched


def test_policy_inputs_validation():
    with pytest.raises(ValueError):
        PI.PolicyInputs(state_action="cartesian")
    with pytest.raises(ValueError):
        PI.PolicyInputs(mask="cloak")                     # needs a sidecar root
    assert PI.PolicyInputs().is_default and not PI.PolicyInputs(pointmap=True).is_default


# ------------------------------------------------------------------ export integration (synthetic episode)
H, W, N, HZ = 48, 64, 10, 15
CAMS = ("left_wrist", "right_wrist", "bird_eye")


def _episode(root, name="ep0"):
    K = {"fx": 60.0, "fy": 60.0, "cx": W / 2, "cy": H / 2}
    meta = {"source": "isaac_sim_test", "robot": "xarm7_bimanual", "arms": {"left": {}, "right": {}}, "record_hz": HZ,
            "calibration_id": "sim-test", "cameras": {c: {"K_color": K, "K_depth": K, "size": [W, H]} for c in CAMS},
            "task": "press_button", "variant": "power", "split": "train", "target_source": "privileged",
            "instruction": "press the power button", "expert": "curobo test", "scene": {"goal": {"type": "press", "button": "power", "arm": "left"}}}
    w = EpisodeWriter(str(root), name, meta); kin = PI.kinematics(); rows = FIX["rows"]
    for i in range(N):
        r = rows[i % len(rows)]; t = (i + 1) / HZ
        arms = {a: {k: r[a][k] for k in ("q", "gripper", "tcp_pos", "tcp_quat")} for a in PI.ARMS}
        act = {a: {"q": r[a]["action_q"], "gripper": r[a]["action_gripper"]} for a in PI.ARMS}
        frames = {c: {"rgb": np.full((H, W, 3), 50 + i, np.uint8), "depth_mm": np.full((H, W), 700, np.uint16),
                      "aligned_mm": (600 + 10 * np.arange(W, dtype=np.uint16))[None].repeat(H, 0)} for c in CAMS}
        Tc = {c: PI.tcp_pose(r["left" if c != "right_wrist" else "right"]) @ PI.T_from([0.0, 0.06, -0.1], np.eye(3)) for c in CAMS}
        w.write_step(1000.0 + i * 0.07, arms, frames, Tc, act, t_sensor={c: t for c in CAMS}, t_sim=t, phase="press", acting_arm="left",
                     object_pose={"pos": [0.1, 0.2, 0.9], "quat": [1, 0, 0, 0]}, buttons={"power": 0.0})
    w.close("success", success=True)
    return Path(root) / name


def _mask_sidecar(tmp_path, ep):
    import hashlib
    masks = {c: np.zeros((N, H, W), bool) for c in ("left_wrist", "right_wrist")}
    masks["left_wrist"][:, H - 3:, W // 2] = True
    info = {"spec": PI.MASK, "cameras": list(masks), "steps": N, "width": W, "height": H}
    p = PI.mask_sidecar_path(tmp_path / "masks", ep); p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, info=np.asarray(json.dumps(info)), **{c: np.packbits(m, axis=-1) for c, m in masks.items()})
    return masks


def test_default_condition_leaves_export_unchanged(tmp_path):
    ep = lx.load_episode(_episode(tmp_path)); ep.update(start=0, end=N, source_steps=N)
    for variant in ("rgb", "rgbd", "rgbd_input"):
        assert lx.build_features(ep, variant) == lx.build_features(ep, variant, None) == lx.build_features(ep, variant, PI.PolicyInputs())
    prof = lx.profile_for(ep["meta"]); lab = lx.episode_labels(ep, True)["vector"]
    with np.load(ep["frames"][3]) as z:
        a = lx.frame_dict(ep, prof, 3, z, "rgb", lab, 1000.0, 0.015, set())
        b = lx.frame_dict(ep, prof, 3, z, "rgb", lab, 1000.0, 0.015, set(), PI.PolicyInputs(), None)
    eq = lambda x, y: np.array_equal(x, y, equal_nan=x.dtype.kind == "f") if isinstance(x, np.ndarray) else x == y
    assert a.keys() == b.keys() and all(eq(a[k], b[k]) for k in a)


def test_conditions_change_only_their_keys(tmp_path):
    ep = lx.load_episode(_episode(tmp_path)); ep.update(start=0, end=N, source_steps=N, skill={"arms": ["left"]})
    base = lx.build_features(ep, "rgb")
    gf = lx.build_features(ep, "rgb", PI.PolicyInputs(state_action="gripper_frame"))
    assert gf["observation.state"]["shape"] == (20,) and gf["action"]["shape"] == (14,) and gf["aux.joint_action"] == base["action"]
    assert [k for k in gf if k.startswith("action")] == ["action"]          # joint actions kept under aux.*, never a 2nd ACTION
    pm = lx.build_features(ep, "rgb", PI.PolicyInputs(pointmap=True))
    assert set(pm) - set(base) == {f"observation.images.{c}_pointmap" for c in CAMS}
    _mask_sidecar(tmp_path, ep)
    mk = lx.build_features(ep, "rgb", PI.PolicyInputs(mask="cloak", mask_root=str(tmp_path / "masks")))
    assert set(mk) - set(base) == {"aux.mask_fraction"} and not any(k.startswith("observation") and "mask" in k for k in mk)


def test_condition_frame_values(tmp_path):
    ep = lx.load_episode(_episode(tmp_path)); ep.update(start=0, end=N, source_steps=N, skill={"arms": ["left"]})
    prof = lx.profile_for(ep["meta"]); lab = lx.episode_labels(ep, True)["vector"]; row = ep["rows"][2]
    pin = PI.PolicyInputs(state_action="gripper_frame", pointmap=True, mask="cloak", mask_root=str(tmp_path / "masks"))
    masks = _mask_sidecar(tmp_path, ep); side = PI.load_mask_sidecar(pin.mask_root, ep)
    with np.load(ep["frames"][2]) as z:
        f = lx.frame_dict(ep, prof, 2, z, "rgb", lab, 1000.0, 0.015, set(), pin, side)
        ref = lx.frame_dict(ep, prof, 2, z, "rgb", lab, 1000.0, 0.015, set())
        assert np.array_equal(f["aux.joint_action"], ref["action"]) and np.array_equal(f["aux.joint_state"], ref["observation.state"])
        assert np.allclose(f["action"], PI.gripper_frame_values(row)["action"]) and f["aux.action_mask"].tolist() == [1] * 7 + [0] * 7
        p, v = PI.eef_pointmap(z["left_wrist_aligned_mm"], lx.K3(ep["meta"]["cameras"]["left_wrist"]["K_color"]),
                               lx.T_color(row["T_world_cam"]["left_wrist"]), PI.tcp_pose(row["arms"]["left"]))
        assert np.array_equal(f["observation.images.left_wrist_pointmap"], PI.encode_pointmap(p, v))
        exp, frac = PI.apply_mask(z["left_wrist_rgb"], masks["left_wrist"][2])
        assert np.array_equal(f["observation.images.left_wrist"], exp) and f["aux.mask_fraction"][0] == pytest.approx(frac)
        assert np.array_equal(f["observation.images.bird_eye"], z["bird_eye_rgb"])        # only wrist cams masked
        assert f["aux.mask_fraction"][1] == 0.0


def test_mask_sidecar_step_count_checked(tmp_path):
    ep = lx.load_episode(_episode(tmp_path)); ep.update(source_steps=N + 1)
    _mask_sidecar(tmp_path, ep)
    with pytest.raises(ValueError):
        PI.load_mask_sidecar(tmp_path / "masks", ep)


@pytest.mark.parametrize("cond", ["gripper_frame", "pointmap", "mask"])
def test_lerobot_round_trip_conditions(tmp_path, cond):
    pytest.importorskip("lerobot", minversion="0.7.0")
    pytest.importorskip("torch")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    d = _episode(tmp_path / "raw"); ep = lx.load_episode(d)
    kw = {"gripper_frame": dict(state_action="gripper_frame"), "pointmap": dict(pointmap=True),
          "mask": dict(mask="cloak", mask_root=str(tmp_path / "masks"))}[cond]
    if cond == "mask":
        _mask_sidecar(tmp_path, ep)
    item = {"dir": str(d), "start": 1, "end": None, "skill": {"name": "press_button", "id": 0, "arg": 0, "arms": ["left"], "instruction": "press the power button"}}
    info = lx.export([item], tmp_path / "ds", "local/test", "rgb", diagnostic=True, policy_inputs=PI.PolicyInputs(**kw))
    assert info["policy_inputs"]["state_action"] == kw.get("state_action", "joint")
    ds = LeRobotDataset("local/test", root=tmp_path / "ds"); it = ds[3]; row = ep["rows"][4]
    if cond == "gripper_frame":
        assert np.allclose(it["action"].numpy(), PI.gripper_frame_values(row)["action"], atol=1e-6)
    if cond == "pointmap":
        with np.load(ep["frames"][4]) as z:
            ref = PI.encode_pointmap(*PI.eef_pointmap(z["bird_eye_aligned_mm"], lx.K3(ep["meta"]["cameras"]["bird_eye"]["K_color"]),
                                                      lx.T_color(row["T_world_cam"]["bird_eye"]), PI.tcp_pose(row["arms"]["left"])))
        got = (it["observation.images.bird_eye_pointmap"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        assert np.array_equal(got, ref)
    if cond == "mask":
        assert it["aux.mask_fraction"].numpy()[0] > 0
