import json, math, os, sys, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pytest
from crossbot.hal import contract as C
from crossbot.hal.episode import EpisodeWriter, validate_episode
from crossbot.hal.safety import SafetyFilter, SafetyConfig, OK, HOLD, STOP
from crossbot.hal.bench import FakeBench
from crossbot.sim2real.runner import BenchRunner

rng = np.random.default_rng(0)


def rand_T(trans=0.3, rot=np.pi):
    v = rng.normal(size=3); v /= np.linalg.norm(v); a = rng.uniform(-rot, rot)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    T = np.eye(4); T[:3, :3] = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K; T[:3, 3] = rng.uniform(-trans, trans, 3); return T


def test_units_gripper_and_rpy_roundtrip():
    assert C.gripper_norm_from_real(850) == 0.0 and C.gripper_norm_from_real(0) == 1.0
    assert abs(C.gripper_sim_from_norm(C.gripper_norm_from_real(425)) - 0.425) < 1e-9
    pose = [312.5, -40.0, 211.0, 179.0, -12.0, 33.0]
    back = C.T_to_xarm_tcp(C.xarm_tcp_to_T(pose))
    assert np.allclose(back[:3], pose[:3]) and np.allclose(back[3:], pose[3:], atol=1e-6)
    assert C.is_rigid(C.xarm_tcp_to_T(pose))


def test_episode_roundtrip_and_validator(tmp_path):
    clock = iter(np.arange(1000.0, 2000.0, 1 / 15)).__next__
    bench = FakeBench(clock=clock)
    meta = {**bench.meta(), "record_hz": 15, "task": "test"}
    w = EpisodeWriter(str(tmp_path), "ep_test", meta)
    run = BenchRunner(bench, lambda o: None, writer=w, mode="shadow", clock=clock, sleep=lambda s: None)
    run.run(12); man = w.close("completed", success=None)
    rep = validate_episode(str(tmp_path / "ep_test"))
    assert rep["ok"], rep["errors"]
    assert rep["version"] == "v1" and rep["steps"] == 12 and man["frames"] == 12
    # corrupt one frame: checksum must catch it
    f = sorted((tmp_path / "ep_test" / "frames").glob("*.npz"))[3]; f.write_bytes(f.read_bytes()[:-10] + b"0123456789")
    assert not validate_episode(str(tmp_path / "ep_test"))["ok"]


def test_existing_sim_episode_on_spark_validates():
    eps = sorted(glob.glob(os.path.expanduser("~/Dhruv/sim_bridge/datasets/raw/*")))
    if not eps:
        pytest.skip("no stored sim episode on this machine")
    rep = validate_episode(eps[-1], check_hashes=True, max_frames=10)
    assert rep["version"] == "sim-v0" and rep["ok"], rep["errors"]
    assert set(rep["cameras"]) == set(C.XARM_CAMERAS)


def _state(q=None, t=10.0, tcp=((-0.25, 0.1, 1.1), (0.25, 0.1, 1.1)), err=0):
    q = np.zeros(7) if q is None else q
    return {a: {"q": q.copy(), "gripper": 0.0, "t": t, "tcp_world": np.array(tcp[i]), "error_code": err} for i, a in enumerate(C.ARMS)}


def test_safety_clamps_limits_and_step():
    sf = SafetyFilter(SafetyConfig(max_joint_step_rad=0.05))
    tgt = np.zeros(7); tgt[1] = 3.0; tgt[3] = -1.0                 # beyond J2 upper and J4 lower limits, and a big step
    out, st, ev = sf.filter({"left": {"q": tgt, "gripper": 1.0}}, _state(), 10.0)
    assert st == OK
    assert np.max(np.abs(out["left"]["q"])) <= 0.05 + 1e-12          # step limited from zero
    assert out["left"]["gripper"] <= 0.15 + 1e-12                    # gripper rate limited
    assert {e["kind"] for e in ev} >= {"clip_limits", "clip_step"}
    assert np.allclose(out["right"]["q"], 0)                         # arm without a command holds


def test_safety_watchdogs_and_latches():
    sf = SafetyFilter()
    assert sf.filter(None, _state(), 10.0)[1] == HOLD                # nothing commanded yet
    sf.filter({"left": {"q": np.zeros(7), "gripper": 0}}, _state(), 10.0)
    assert sf.filter(None, _state(t=10.5), 10.5)[1] == HOLD          # command watchdog
    assert sf.filter({"left": {"q": np.zeros(7), "gripper": 0}}, _state(t=10.0), 10.6)[1] == STOP   # stale state
    with pytest.raises(PermissionError):
        sf.reset(operator_ack=False)
    sf.reset(operator_ack=True)
    assert sf.filter({"left": {"q": np.zeros(7), "gripper": 0}}, _state(t=11.0, err=31), 11.0)[1] == STOP   # robot error
    sf.reset(True)
    assert sf.filter({"left": {"q": np.zeros(7), "gripper": 0}}, _state(t=12.0, tcp=((0, 0.1, 1.1), (0.05, 0.1, 1.1))), 12.0)[1] == STOP  # arms too close
    sf.reset(True)
    assert sf.filter({"left": {"q": np.zeros(7), "gripper": 0}}, _state(t=13.0, tcp=((0, 0.1, 0.80), (0.3, 0.1, 1.1))), 13.0)[1] == STOP  # below table
    sf.reset(True); sf.estop()
    assert sf.filter({"left": {"q": np.zeros(7), "gripper": 0}}, _state(t=14.0), 14.0)[1] == STOP
    sf.reset(True)
    bad = np.zeros(7); bad[2] = np.nan
    assert sf.filter({"left": {"q": bad, "gripper": 0}}, _state(t=15.0), 15.0)[1] == STOP


def test_shadow_mode_never_sends_execute_does():
    clock = iter(np.arange(0.0, 100.0, 1 / 15)).__next__
    pol = lambda o: {"left": {"q": np.asarray(o["state"]["left"]["q"]) + 0.01, "gripper": 0.5}}
    b = FakeBench(clock=clock); s = BenchRunner(b, pol, mode="shadow", clock=clock, sleep=lambda x: None).run(10)
    assert b.sent == [] and s["sent"] == 0
    b2 = FakeBench(clock=clock); s2 = BenchRunner(b2, pol, mode="execute", clock=clock, sleep=lambda x: None).run(10)
    assert len(b2.sent) == 10 and s2["sent"] == 10


def test_real_motion_gate():
    from crossbot.hal.xarm_real import XArmBimanual
    os.environ.pop("CROSSBOT_ALLOW_REAL_MOTION", None)
    with pytest.raises(PermissionError):
        XArmBimanual({"left": "192.0.2.1"}, {"left": np.eye(4)}, enable_motion=True)


def test_hand_eye_recovers_known_mount():
    from crossbot.sim2real.handeye import solve_eye_in_hand, solve_eye_to_hand, rotation_diversity_deg
    X = np.eye(4); X[:3, :3] = rand_T(rot=0.6)[:3, :3]; X[:3, 3] = [0.0675, -0.0175, 0.035]   # ~UFactory stand offsets
    board = rand_T(); board[:3, 3] = [0.4, 0.0, 0.0]
    noise = lambda T: T @ (lambda N: N)(np.block([[np.eye(3) + np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]]) * rng.normal(0, 0.0015), rng.normal(0, 0.0005, (3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]))
    poses = [rand_T(0.2, 0.8) @ np.diag([1, 1, 1, 1]) for _ in range(20)]
    for P in poses:
        P[:3, 3] += [0.4, 0, 0.3]
    cam_board = [noise(np.linalg.inv(P @ X) @ board) for P in poses]
    Xh, spread = solve_eye_in_hand(poses, cam_board)
    assert np.linalg.norm(Xh[:3, 3] - X[:3, 3]) < 0.003 and spread["trans_std_mm"] < 5
    assert rotation_diversity_deg(poses) > 30
    # eye-to-hand: fixed camera, board in gripper
    cam = rand_T(); grip_board = rand_T(0.05, 0.5)
    cam_board2 = [noise(np.linalg.inv(cam) @ P @ grip_board) for P in poses]
    Ch, spread2 = solve_eye_to_hand(poses, cam_board2)
    assert np.linalg.norm(Ch[:3, 3] - cam[:3, 3]) < 0.005 and spread2["trans_std_mm"] < 5


def test_charuco_render_and_detect():
    cv2 = pytest.importorskip("cv2")
    from crossbot.sim2real.handeye import make_board, render_board, detect_board_pose
    board = make_board(); K = np.array([[616.9, 0, 424], [0, 616.9, 240], [0, 0, 1.0]])
    T = np.eye(4); T[:3, :3] = C.rpy_to_matrix(0.15, -0.1, 0.05); T[:3, 3] = [-0.13, -0.09, 0.55]   # OpenCV board frame: x right, y down, z into the board
    img = render_board(board, K, T)
    r = detect_board_pose(img, K, None, board)
    assert r["ok"] and r["corners"] >= 20 and r["reproj_px"] < 1.0
    assert np.linalg.norm(r["T_cam_board"][:3, 3] - T[:3, 3]) < 0.005


def test_sysid_recovers_delay_and_tau():
    from crossbot.sim2real.sysid import fit_first_order_delay
    dt, d, tau = 1 / 100, 6, 0.08
    t = np.arange(0, 6, dt); u = np.where((t % 2) < 1, 0.3, -0.2) + 0.05 * np.sin(3 * t); y = np.zeros_like(u); k = 1 - np.exp(-dt / tau)
    for i in range(len(t) - 1):
        y[i + 1] = y[i] + k * ((u[i - d] if i >= d else 0) - y[i])
    f = fit_first_order_delay(t, u, y + rng.normal(0, 1e-4, len(y)))
    assert abs(f["delay_s"] - d * dt) < 0.011 and abs(f["tau_s"] - tau) / tau < 0.1


def test_depth_noise_metric():
    from crossbot.sim2real.gap import depth_stats
    K = {"fx": 600.0, "fy": 600.0, "cx": 64.0, "cy": 48.0}
    flat = np.full((96, 128), 800, np.uint16); noisy = (800 + rng.normal(0, 4, (96, 128))).astype(np.uint16); noisy[:10] = 0
    a, b = depth_stats(flat, K), depth_stats(noisy, K)
    assert a["plane_residual_mm"] < 0.5 and 2 < b["plane_residual_mm"] < 6 and b["valid_fraction"] < 1



def _quat_to_R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def test_twin_sync_optical_to_usd():
    from crossbot.sim2real.twin_sync import calibration_to_twin, FLIP
    Tw = rand_T(); Tc = rand_T(0.1)
    out = calibration_to_twin({"id": "x", "T_world_base": {"left": Tw.tolist()}, "T_world_cam": {"bird_eye": Tw.tolist()}, "T_tcp_cam": {"left_wrist": Tc.tolist()}})
    assert np.allclose(_quat_to_R(*out["cameras"]["bird_eye"]["quat"]) @ FLIP, Tw[:3, :3], atol=1e-9)   # USD camera -> optical
    assert np.allclose(_quat_to_R(*out["arms"]["left"]["quat"]), Tw[:3, :3], atol=1e-9)
    T_gb_tcp = np.eye(4); T_gb_tcp[:3, 3] = [0, 0, 0.172]                                              # default: twin TCP offset
    assert np.allclose(out["cameras"]["left_wrist"]["T_parent_optical"], T_gb_tcp @ Tc)
