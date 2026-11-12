"""Tests for crossbot.sensors: lidar profiles, suite specs, ROS layouts, noise and the Unitree state translator.
The Isaac numeric check (crossbot/sensors/isaac_lidar_check.py) needs Isaac Sim and is run separately."""
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from crossbot.sensors import lidar_profiles as lp
from crossbot.sensors import noise, ros_contract as rc, unitree_state as us
from crossbot.sensors.specs import (load_suite, matrix_to_quat_wxyz, quat_wxyz_to_matrix, rpy_to_matrix,
                                    rpy_to_quat_wxyz, validate_suite)

ROOT = Path(__file__).resolve().parents[1]
# profile keys used by the JSON files Isaac Sim 6.0.1 ships (omni.sensors.nv.common data/lidar Example_Rotary.json,
# Hesai_QT64.json, Simple_Example_Solid_State.json)
SHIPPED_PROFILE_KEYS = {
    "scanType", "intensityProcessing", "rotationDirection", "rayType", "nearRangeM", "farRangeM",
    "startAzimuthOffsetDeg", "rangeResolutionM", "rangeAccuracyM", "peakPowerW", "minReflectance",
    "minReflectanceRange", "wavelengthNm", "pulseTimeNs", "azimuthErrorMean", "azimuthErrorStd",
    "elevationErrorMean", "elevationErrorStd", "maxReturns", "scanRateBaseHz", "patternFiringRateHz",
    "numberOfEmitters", "numberOfChannels", "rangeCount", "ranges", "stateResolutionStep", "emitterStateCount",
    "emitterStates", "intensityMappingType", "validStartAzimuthDeg", "validEndAzimuthDeg", "reflectionPowerFraction",
    "effectiveApertureSize", "focusDistM", "avgPowerW", "reportRateBaseHz", "numLines", "numRaysPerLine",
    "minDistBetweenEchosM", "rangeOffsetM"}  # last two: USD schema attributes (near returns, robot self-occlusion)


@pytest.mark.parametrize("fn,pps,vfov", [(lp.mid360_profile, 200000, (-7, 52)), (lp.l1_profile, 21600, (0, 90))])
def test_lidar_profile_numbers(fn, pps, vfov):
    prof = fn()
    p = prof["profile"]
    assert set(p) <= SHIPPED_PROFILE_KEYS
    assert {"class", "type", "name", "driveWorksId", "profile"} <= set(prof)
    st = p["emitterStates"][0]
    n = p["numberOfEmitters"]
    assert n < 1024 and all(len(st[k]) == n for k in ("azimuthDeg", "elevationDeg", "fireTimeNs", "channelId"))
    assert "bank" not in st  # Isaac rejects bank ids without numLines (seen on the Spark)
    assert all(b >= a for a, b in zip(st["fireTimeNs"], st["fireTimeNs"][1:]))  # Isaac requires monotonic fire times
    assert max(st["fireTimeNs"]) < 1e9 / p["patternFiringRateHz"]
    assert n * p["patternFiringRateHz"] == pps
    el = st["elevationDeg"]
    assert min(el) >= vfov[0] - 1e-6 and max(el) <= vfov[1] + 1e-6
    assert max(el) - min(el) > 0.97 * (vfov[1] - vfov[0])
    blind = {"Livox": 0.1, "Unitree": 0.05}[prof["name"].split()[0]] if prof["name"].split()[0] in ("Livox", "Unitree") else None
    assert blind is not None and abs(p["rangeOffsetM"] + p["nearRangeM"] - blind) < 1e-9  # offset clears robot shells
    assert p["patternFiringRateHz"] >= 360  # 180 Hz firings alias with 180/200 Hz physics and lose most of the scan


def test_usda_matches_isaac_omnilidar_schema(tmp_path):
    paths = lp.write_assets(tmp_path)
    for name, path in paths.items():
        txt = path.read_text()
        assert txt.startswith("#usda 1.0")
        assert f'def OmniLidar "{name}"' in txt and '"OmniSensorGenericLidarCoreAPI"' in txt
        for attr in ("scanType", "scanRateBaseHz", "patternFiringRateHz", "numberOfEmitters", "nearRangeM",
                     "farRangeM", "emitterState:s001:elevationDeg", "emitterState:s001:fireTimeNs"):
            assert f"omni:sensor:Core:{attr} =" in txt
        assert "omni:sensor:tickRate" in txt
        js = json.loads((path.with_suffix(".json")).read_text())
        assert js["profile"]["numberOfEmitters"] == lp.PROFILES[name]()["profile"]["numberOfEmitters"]


def test_repo_assets_up_to_date(tmp_path):
    fresh = lp.write_assets(tmp_path)
    for name, p in fresh.items():
        committed = ROOT / "assets" / "lidar_configs" / p.parent.name / p.name
        assert committed.read_text() == p.read_text(), f"regenerate {committed}"


@pytest.mark.parametrize("robot", ["g1", "go2"])
def test_suites_valid(robot):
    s = load_suite(robot)
    assert validate_suite(s) == []
    for sen in s.sensors.values():
        if sen.kind in ("lidar",):
            assert sen.isaac["profile"] in lp.PROFILES
            assert any(t.type == "sensor_msgs/msg/PointCloud2" for t in sen.topics)


def test_urdf_mounts():
    g1, go2 = load_suite("g1"), load_suite("go2")
    m = g1.sensors["mid360"]
    assert (m.parent_link, m.xyz, m.rpy) == ("torso_link", [0.0002835, 0.00003, 0.41618], [0.0, 0.04014257279586953, 0.0])
    d = g1.sensors["d435"]
    assert d.xyz == [0.0576235, 0.01753, 0.42987] and abs(d.rpy[1] - 0.8307767239493009) < 1e-12
    l1 = go2.sensors["l1"]
    assert (l1.parent_link, l1.xyz, l1.rpy) == ("base", [0.28945, 0.0, -0.046825], [0.0, 2.8782, 0.0])
    assert g1.sensors["mid360"].topics[0].frame_id == "livox_frame"
    assert l1.topics[0].name == "/utlidar/cloud" and l1.topics[0].frame_id == "utlidar_lidar"
    assert len(g1.joints["motor_order"]) == 29 and len(go2.joints["motor_order"]) == 12


def test_rotation_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        rpy = rng.uniform(-3, 3, 3)
        R = rpy_to_matrix(rpy)
        assert np.allclose(quat_wxyz_to_matrix(matrix_to_quat_wxyz(R)), R, atol=1e-9)
    # URDF convention: pitch rotates +x towards -z
    assert np.allclose(rpy_to_matrix([0, np.pi / 2, 0]) @ [1, 0, 0], [0, 0, -1], atol=1e-12)
    assert np.allclose(rpy_to_quat_wxyz([0, 0, 0]), [1, 0, 0, 0])


def test_livox_layout_and_roundtrip():
    L = rc.LIVOX_XYZRTLT
    dt = L.dtype()
    assert dt.itemsize == 26 and dt.fields["timestamp"][1] == 18 and dt.fields["line"][1] == 17
    xyz = np.array([[1, 2, 3], [4, 5, 6]], float)
    cols = rc.livox_cloud_columns(xyz, np.array([0, 5000]), np.array([0, 5]))
    back = rc.unpack_points(L, rc.pack_points(L, **cols))
    assert np.allclose(back["x"], [1, 4]) and list(back["line"]) == [0, 1] and back["timestamp"][1] == 5000
    U = rc.UNILIDAR_XYZIRT.dtype()
    assert U.itemsize == 32 and U.fields["intensity"][1] == 16 and U.fields["ring"][1] == 20


def test_spherical_to_xyz():
    p = rc.spherical_to_xyz(np.array([0, 90, 0]), np.array([0, 0, 90]), np.array([2, 3, 4]))
    assert np.allclose(p, [[2, 0, 0], [0, 3, 0], [0, 0, 4]], atol=1e-9)


def test_rechunker_15hz():
    ch = rc.ScanRechunker(1 / 15)
    t = np.arange(0, 1.0, 1 / 21600)
    ch.push(t, np.zeros((len(t), 3)), ring=np.zeros(len(t), np.uint16))
    chunks = ch.pop(1.0)
    assert len(chunks) == 15
    sizes = [len(c[1]) for c in chunks]
    assert all(abs(s - 1440) <= 1 for s in sizes)
    assert all(c[3].max() < 1 / 15 + 1e-9 for c in chunks)


def test_imu_white_noise_matches_density():
    m = noise.ImuNoiseModel.from_spec({"chip": "ICM-40609-D"}, seed=1)
    dt = 1 / 200
    g = np.array([m.apply(np.zeros(3), np.zeros(3), dt)[0] for _ in range(20000)])
    expected = noise.DATASHEETS["ICM-40609-D"]["gyro_noise_density"] / np.sqrt(dt)
    assert abs(g.std() / expected - 1) < 0.03
    assert np.allclose(noise.ideal_accelerometer(np.eye(3), np.zeros(3)), [0, 0, noise.G0])


def test_lidar_range_noise_limits():
    n = noise.LidarRangeNoise(0.02, 0.1, 40, seed=0)
    pts, keep = n.apply(np.array([[0.05, 0, 0], [5, 0, 0], [50, 0, 0]]))
    assert list(keep) == [False, True, False] and abs(np.linalg.norm(pts[0]) - 5) < 0.2


def test_crc_table_matches_unitree_reference():
    rng = np.random.default_rng(3)
    for n in (1, 7, 64):
        w = [int(x) for x in rng.integers(0, 2 ** 32, n, dtype=np.uint64)]
        assert us.crc32_core(w) == us.crc32_core_reference(w)


def test_lowstate_pack_sizes_and_crc():
    assert struct.calcsize(us.PACK_GO_LOWSTATE) == 1180 and struct.calcsize(us.PACK_HG_LOWSTATE) == 2092
    imu = us.imu_state([1, 0, 0, 0], [0, 0, 0], [0, 0, 9.81])
    a = us.g1_lowstate([0.1] * 29, [0.0] * 29, [0.0] * 29, imu, tick=7)
    b = us.g1_lowstate([0.1] * 29, [0.0] * 29, [0.0] * 29, imu, tick=7)
    c = us.g1_lowstate([0.2] + [0.1] * 28, [0.0] * 29, [0.0] * 29, imu, tick=7)
    assert a["crc"] == b["crc"] != c["crc"]
    packed = struct.pack(us.PACK_HG_LOWSTATE, *us._flat_hg(a))
    assert us.crc32_core_reference(us._words(packed)) == a["crc"]
    g = us.go2_lowstate([0.0] * 12, [0.0] * 12, [0.0] * 12, imu, [20, 21, 22, 23], tick=1)
    assert len(g["motor_state"]) == 20 and g["foot_force"] == [20, 21, 22, 23] and g["crc"] != 0


def test_quat_rpy():
    q = rpy_to_quat_wxyz([0.1, -0.2, 0.3])
    assert np.allclose(us.quat_wxyz_to_rpy(q), [0.1, -0.2, 0.3], atol=1e-9)


def test_fill_rosidl_messages_if_built():
    hg = pytest.importorskip("unitree_hg.msg")
    imu = us.imu_state([1, 0, 0, 0], [0.1, 0, 0], [0, 0, 9.81])
    m = us.fill_msg(hg.LowState(), us.g1_lowstate([0.1] * 29, [0.0] * 29, [0.0] * 29, imu, tick=3))
    assert abs(m.motor_state[0].q - 0.1) < 1e-6 and m.imu_state.quaternion[0] == 1.0 and m.crc != 0
