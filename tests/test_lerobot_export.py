"""crossbot-episode/v1 -> LeRobot export: naming/label/gate invariants (numpy only) and, when LeRobot >= 0.7 is
installed, a real write -> LeRobotDataset round trip on a tiny synthetic episode (depth must be bit-exact)."""
import json
from pathlib import Path
import numpy as np
import pytest
from crossbot.hal.episode import EpisodeWriter, validate_episode
from crossbot.datasets import lerobot_export as lx

H, W, N, HZ = 48, 64, 12, 15
CAMS = ("left_wrist", "bird_eye")


def _meta(**over):
    K = {"fx": 60.0, "fy": 60.0, "cx": W / 2, "cy": H / 2}
    m = {"source": "isaac_sim_test", "robot": "xarm7_bimanual", "arms": {"left": {}, "right": {}}, "record_hz": HZ,
         "calibration_id": "sim-test", "cameras": {c: {"K_color": K, "K_depth": {**K, "fx": 45.0, "fy": 45.0}, "size": [W, H]} for c in CAMS},
         "task": "press_button", "variant": "one_cup", "split": "train", "target_source": "privileged",
         "instruction": "press the one cup button", "expert": "curobo test"}
    m.update(over)
    return m


def _write(root, name="ep0", n=N, gap_at=None, stale=False, **meta_over):
    rng = np.random.default_rng(0)
    w = EpisodeWriter(str(root), name, _meta(**meta_over))
    base = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    t = 0.0
    for i in range(n):
        t += (1.0 / HZ) * (3 if gap_at is not None and i == gap_at else 1)
        frames = {}
        for c in CAMS:
            rgb = base.copy() if not (stale and i == 0) else (255 - base)
            rgb[i % H, :, :] = 255
            d = rng.integers(200, 4000, (H, W)).astype(np.uint16); d[0, :5] = 0
            frames[c] = {"rgb": rgb, "depth_mm": d, "aligned_mm": (d // 2).astype(np.uint16)}
        Tc = {c: np.eye(4) for c in CAMS}; Tc["bird_eye"][:3, 3] = [0.1, 0.2, 1.5 + 0.01 * i]
        arms = {a: {"q": [0.1 * i] * 7, "gripper": 0.5, "tcp_pos": [0, 0, 1], "tcp_quat": [1, 0, 0, 0]} for a in ("left", "right")}
        act = {a: {"q": [0.1 * i + 0.01] * 7, "gripper": 1.0} for a in ("left", "right")}
        w.write_step(1000.0 + i * 0.3, arms, frames, Tc, act, t_sensor={c: t for c in CAMS}, t_sim=t, phase="approach",
                     object_pose={"pos": [0.1, 0.2, 0.9], "quat": [1, 0, 0, 0]}, buttons={"one_cup": 0.001 * i})
    w.close("success", success=True)
    return Path(root) / name


def test_policy_safe_key_names(tmp_path):
    ep = lx.load_episode(_write(tmp_path))
    for variant in ("rgb", "rgbd"):
        f = lx.build_features(ep, variant)
        obs = [k for k in f if k.startswith("observation")]
        assert all(k == "observation.state" or k.startswith("observation.images.") for k in obs), obs
        assert [k for k in f if k.startswith("action")] == ["action"]
        assert all(f[k]["dtype"] == "video" for k in f if k.startswith("observation.images.") and "depth" not in k)
    assert not any("depth" in k for k in lx.build_features(ep, "rgb"))
    d = [k for k, v in lx.build_features(ep, "rgbd").items() if "depth" in k and v["dtype"] == "image"]
    assert len(d) == 2 * len(CAMS)
    assert all(lx.build_features(ep, "rgbd")[k]["info"] == {"is_depth_map": True, "depth_unit": "mm"} for k in d)


def test_labels_and_gate_pass(tmp_path):
    ep = lx.load_episode(_write(tmp_path))
    lab = lx.episode_labels(ep, diagnostic=False)
    assert lab["vector"].tolist() == [1, 1, 0, 1, 0, 0]
    g = lx.gate_episode(ep, validate_episode)
    assert g["ok"], g


@pytest.mark.parametrize("kw,needle", [
    ({"gap_at": 5}, "simulator clock"), ({"stale": True}, "stale render"), ({"target_source": None}, "target_source"),
    ({"instruction": None}, "instruction"), ({"excluded_from_training": True}, "excluded_from_training"), ({"split": None}, "split")])
def test_gate_failures(tmp_path, kw, needle):
    ep = lx.load_episode(_write(tmp_path, **kw))
    g = lx.gate_episode(ep)
    assert not g["ok"] and any(needle in e for e in g["errors"]), g["errors"]


def test_depth_frame_offset_sign():
    # alignment.py: X_colour = X_depth - tx, so the depth origin is at (-tx, 0, 0) in the colour optical frame.
    T = lx.T_color_depth(0.015)
    assert np.allclose(T @ np.array([0, 0, 0, 1.0]), [-0.015, 0, 0, 1])
    p_depth = np.array([0.2, 0.1, 1.0, 1.0])
    assert np.allclose((T @ p_depth)[:3], p_depth[:3] - [0.015, 0, 0])


def test_frame_values(tmp_path):
    ep = lx.load_episode(_write(tmp_path))
    prof = lx.profile_for(ep["meta"])
    with np.load(ep["frames"][3]) as z:
        f = lx.frame_dict(ep, prof, 3, z, "rgbd", np.zeros(6, np.int64), ep["rows"][0]["t_wall"], 0.015, set())
        assert f["observation.images.bird_eye_depth_raw"].dtype == np.uint16 and f["observation.images.bird_eye_depth_raw"].shape == (H, W, 1)
        assert np.array_equal(f["observation.images.bird_eye_depth_aligned"][..., 0], z["bird_eye_aligned_mm"])
    assert f["observation.state"].shape == (16,) and np.isclose(f["observation.state"][0], 0.3)
    assert np.isclose(f["action"][7], 1.0) and f["task"] == "press the one cup button"
    assert np.isclose(f["camera.bird_eye.T_world_color"].reshape(4, 4)[2, 3], 1.53)
    assert np.isclose(f["camera.bird_eye.T_world_depth"].reshape(4, 4)[0, 3], 0.1 - 0.015)


def test_lerobot_round_trip(tmp_path):
    pytest.importorskip("lerobot", reason="LeRobot not installed in this environment")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, CODEBASE_VERSION
    if CODEBASE_VERSION != "v3.0":
        pytest.skip(f"needs dataset v3.0, have {CODEBASE_VERSION}")
    eps = [_write(tmp_path / "raw", f"ep{i}") for i in range(2)]
    info = lx.export(eps, tmp_path / "ds", "test/crossbot-rgbd", "rgbd", diagnostic=False, validate=validate_episode)
    assert info["parquet_recompress"]["after_bytes"] > 0
    ds = LeRobotDataset("test/crossbot-rgbd", root=tmp_path / "ds", video_backend="pyav")
    assert ds.num_episodes == 2 and len(ds) == 2 * N and ds.fps == HZ
    assert set(ds.meta.depth_keys) == {f"observation.images.{c}_{k}" for c in CAMS for k in ("depth_raw", "depth_aligned")}
    src = lx.load_episode(eps[1])
    for fi in (0, 5, N - 1):
        it = ds[N + fi]
        assert int(it["episode_index"]) == 1 and int(it["frame_index"]) == fi
        assert abs(float(it["timestamp"]) - fi / HZ) < 1e-6
        with np.load(src["frames"][fi]) as z:
            for c in CAMS:
                d = it[f"observation.images.{c}_depth_raw"].numpy().reshape(H, W)
                assert np.array_equal(d.astype(np.float64), z[f"{c}_depth_mm"].astype(np.float64))
                a = it[f"observation.images.{c}_depth_aligned"].numpy().reshape(H, W)
                assert np.array_equal(a.astype(np.float64), z[f"{c}_aligned_mm"].astype(np.float64))
                assert tuple(it[f"observation.images.{c}"].shape) == (3, H, W)
    prov = [json.loads(l) for l in (tmp_path / "ds" / "meta" / "crossbot_episodes.jsonl").read_text().splitlines()]
    assert [p["episode_index"] for p in prov] == [0, 1] and all(p["gate"]["ok"] for p in prov)
    rgb = lx.export(eps[:1], tmp_path / "ds_rgb", "test/crossbot-rgb", "rgb", diagnostic=False)
    assert not any("depth" in k for k in json.loads((tmp_path / "ds_rgb" / "meta" / "info.json").read_text())["features"])
    assert rgb["variant"] == "rgb"


def test_content_gate_refuses(tmp_path):
    pytest.importorskip("lerobot", reason="LeRobot not installed in this environment")
    ep = _write(tmp_path / "raw", "bad", target_source=None)
    with pytest.raises(ValueError, match="dataset-content gate failed"):
        lx.export([ep], tmp_path / "ds", "test/x", "rgb", diagnostic=False)
