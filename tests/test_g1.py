"""G1 whole-body control, arm IK and Revo2 mapping (Cross-Bot). Policy tests need the policy files on the Spark
(~/Dhruv/policies/g1 or $CROSSBOT_G1_POLICY_DIR) and skip elsewhere."""
import numpy as np
import pytest

from crossbot.robots.g1 import model as M
from crossbot.robots.g1.ik import ArmIK, rot_log, quat_xyzw_to_matrix, matrix_to_quat_xyzw
from crossbot.robots.revo2 import Revo2Hand, Revo2SimBackend, DOF

AGILE_NPZ = None
try:
    from crossbot.robots.g1 import wbc as W
    AGILE_NPZ = W.POLICY_DIR / "agile" / "Velocity-Height-G1-History-v0.npz"
    GR00T_NPZ = W.POLICY_DIR / "gr00t_wbc" / "GR00T-WholeBodyControl-Walk.npz"
except Exception:          # pragma: no cover
    W = None
need_agile = pytest.mark.skipif(W is None or not AGILE_NPZ.exists(), reason="AGILE policy npz not present")
need_gr00t = pytest.mark.skipif(W is None or not GR00T_NPZ.exists(), reason="GR00T WBC policy npz not present")


# ---------- model ----------
def test_model_groups_and_limits_from_urdf():
    m = M.default_model()
    assert len(M.BODY_JOINTS) == 29 and len(set(M.BODY_JOINTS)) == 29
    assert M.BODY_JOINTS[:12] == M.LEG_JOINTS and M.BODY_JOINTS[12:15] == M.WAIST_JOINTS
    assert M.BODY_INDEX["left_shoulder_pitch_joint"] == 15 and M.BODY_INDEX["right_wrist_yaw_joint"] == 28
    lo, hi = m.limits(M.BODY_JOINTS)
    assert np.all(hi > lo)
    assert m.joints["left_knee_joint"].lower == pytest.approx(-0.087267) and m.joints["left_knee_joint"].upper == pytest.approx(2.8798)
    assert m.joints["waist_roll_joint"].upper == pytest.approx(0.52)
    assert m.joints["right_shoulder_roll_joint"].lower == pytest.approx(-2.2515)


def test_sensor_mounts_from_urdf():
    s = M.default_model().sensor_mounts()
    assert set(s) == set(M.SENSOR_LINKS)
    assert s["mid360_link"]["parent"] == "torso_link" and s["imu_in_pelvis"]["parent"] == "pelvis"
    assert s["d435_link"]["xyz"] == pytest.approx([0.0576235, 0.01753, 0.42987])
    assert s["d435_link"]["rpy"][1] == pytest.approx(0.8307767239493009)
    T = np.array(s["imu_in_pelvis"]["T_pelvis_zero_waist"])
    assert T[:3, 3] == pytest.approx([0.04525, 0.0, -0.08339])


def test_agile_descriptor_matches_urdf_joint_set():
    import json
    from pathlib import Path
    d = json.loads((Path(M.__file__).resolve().parents[3] / "configs/policies/agile_g1_velocity_height.json").read_text())
    assert sorted(d["joint_names"]) == sorted(M.BODY_JOINTS)
    assert sorted(d["leg_joint_names"]) == sorted(M.LEG_JOINTS)


def test_gravity_torques_match_potential_energy_gradient():
    """Holding torque = d(potential energy)/dq for the arm + Revo2 hand subtree, with URDF masses."""
    m = M.default_model()
    names = M.ARM_JOINTS["left"]
    g = np.array([0.4, -1.1, -9.7])
    q = np.array([-0.5, 0.3, -0.2, 0.9, -0.1, 0.3, 0.2])
    first = m.joints[names[0]]

    def pe(v):
        qq = dict(zip(names, v))
        P = m.subtree_poses(first.parent, qq, m.transform("torso_link", first.parent, qq))
        return sum(-mass * g @ (P[l][:3, :3] @ c + P[l][:3, 3]) for l, (mass, c) in m.inertials.items()
                   if l in P and l != first.parent)
    tau = m.gravity_torques("torso_link", names, dict(zip(names, q)), g)
    num = np.array([(pe(q + 1e-6 * np.eye(7)[i]) - pe(q - 1e-6 * np.eye(7)[i])) / 2e-6 for i in range(7)])
    assert np.abs(tau - num).max() < 1e-5
    mass = sum(m.inertials[l][0] for l in m.descendants("left_shoulder_pitch_link") if l in m.inertials)
    assert 3.0 < mass < 4.5                       # G1 arm + Revo2 hand from the URDF (3.76 kg)


# ---------- IK ----------
def test_fk_matches_generic_urdf_transform_and_jacobian():
    rng = np.random.default_rng(0)
    m = M.default_model()
    for side in ("left", "right"):
        ik = ArmIK(side)
        q = rng.uniform(ik.lo, ik.hi)
        T, J = ik.fk(q, with_jacobian=True)
        assert np.allclose(T, m.transform("torso_link", M.WRIST_LINK[side], dict(zip(ik.joint_names, q))), atol=1e-12)
        eps, Jn = 1e-6, np.zeros((6, 7))
        for i in range(7):
            dq = q.copy(); dq[i] += eps
            Td = ik.fk(dq)
            Jn[:3, i] = (Td[:3, 3] - T[:3, 3]) / eps
            Jn[3:, i] = rot_log(Td[:3, :3] @ T[:3, :3].T) / eps
        assert np.abs(J - Jn).max() < 1e-5


def test_ik_reaches_reachable_poses_within_limits():
    rng = np.random.default_rng(1)
    errs, rots = [], []
    for _ in range(60):
        for side in ("left", "right"):
            ik = ArmIK(side)
            qt = rng.uniform(ik.lo * 0.8, ik.hi * 0.8)
            q0 = np.clip(qt + rng.normal(0, 0.3, 7), ik.lo, ik.hi)
            q, info = ik.solve(ik.fk(qt), q0=q0, iters=100)
            assert np.all(q >= ik.lo - 1e-12) and np.all(q <= ik.hi + 1e-12)
            errs.append(info["pos_err"]); rots.append(info["rot_err"])
    assert np.max(errs) < 3e-3 and np.median(errs) < 1e-3
    assert np.max(rots) < 0.02


def test_ik_front_workspace_from_zero_pose():
    """Reaching poses in front of the torso (wrist 0.24-0.32 m forward), defined by joint configs so they are reachable,
    solved from q=0 as a fresh VLA/planner request would be: full pose within 1 mm / 0.01 rad."""
    for side, sgn in (("right", 1.0), ("left", -1.0)):
        ik = ArmIK(side)
        for c in ([-0.4, -0.2, 0.1, 1.0, 0.2, 0.1, 0.0], [-0.8, -0.1, 0.3, 1.2, 0.0, -0.2, 0.1],
                  [-0.3, -0.4, 0.0, 0.6, 0.5, 0.3, -0.2], [-1.0, 0.1, -0.2, 1.5, -0.3, 0.0, 0.2],
                  [-0.6, -0.3, 0.2, 0.3, 0.0, 0.4, 0.0]):
            c = np.array(c) * np.array([1, sgn, sgn, 1, sgn, 1, sgn])             # mirror roll/yaw joints for the left arm
            T = ik.fk(np.clip(c, ik.lo, ik.hi))
            assert T[0, 3] > 0.2
            q, info = ik.solve(T, q0=np.zeros(7), iters=200)
            assert info["pos_err"] < 1e-3 and info["rot_err"] < 1e-2, (side, c, info)


def test_ik_clamps_unreachable_target_to_limits():
    ik = ArmIK("left")
    T = np.eye(4); T[:3, 3] = (2.0, 0.5, 0.0)            # 2 m away: unreachable
    q, info = ik.solve(T, q0=np.zeros(7), iters=50)
    assert not info["converged"]
    assert np.all(q >= ik.lo) and np.all(q <= ik.hi)


# ---------- Revo2 ----------
def test_revo2_roundtrip_and_mimic_ratios():
    rng = np.random.default_rng(2)
    for side in ("left", "right"):
        h = Revo2Hand(side)
        assert len(h.actuated) == 6 and len(h.joint_names) == 11
        assert h.hi == pytest.approx([1.0472, 1.5184, 1.4661, 1.4661, 1.4661, 1.4661])
        for _ in range(20):
            c = rng.uniform(0, 1, 6)
            t = h.to_joint_targets(c)
            assert h.from_joint_positions(t) == pytest.approx(c, abs=1e-12)
            assert t[f"{side}_thumb_distal_joint"] == pytest.approx(t[f"{side}_thumb_proximal_joint"])
            for f in ("index", "middle", "ring", "pinky"):
                p, d = t[f"{side}_{f}_proximal_joint"], t[f"{side}_{f}_distal_joint"]
                assert d == pytest.approx(min(1.155 * p, 1.693), abs=1e-9)
        assert h.to_joint_targets([2, -1, 0.5, 0.5, 0.5, 0.5])[f"{side}_thumb_proximal_joint"] == pytest.approx(1.0472)


def test_revo2_sdk_scaling_and_order():
    assert DOF == ("thumb_flex", "thumb_rot", "index", "middle", "ring", "pinky")    # bc_stark_sdk FingerId order
    c = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 0.3337])
    p = Revo2Hand.to_sdk_positions(c)
    assert p == [0, 250, 500, 750, 1000, 334]
    assert Revo2Hand.from_sdk_positions(p) == pytest.approx(c, abs=1e-3)
    sim = Revo2SimBackend()
    sim.command("left", "fist")
    assert len(sim.joint_targets()) == 22


# ---------- whole-body controller ----------
def _standing_state(ctrl):
    q = ctrl.lower.default_q.copy()
    return W.RobotState(np.array([0, 0, 0, 1.0]), np.zeros(3), q, np.zeros(29))


@need_agile
def test_agile_shapes_clamping_history_and_determinism():
    c = W.G1WholeBodyController("agile", history_init="exported")
    s = _standing_state(c)
    assert c.clamp_command(W.BaseCommand(vx=5, vy=-3, wz=9, height=0.1)).tolist() == pytest.approx([1.5, -0.5, 1.0, 0.4])
    assert c.clamp_command(W.BaseCommand()).tolist() == pytest.approx([0, 0, 0, 0.72])
    # determinism vs a direct NpGraph call with the same feeds
    ref = W.NpGraph(str(AGILE_NPZ))
    feeds = c.lower.feeds(c.clamp_command(W.BaseCommand(vx=0.3)), s)
    direct = ref(feeds)
    out = c.step(W.BaseCommand(vx=0.3), s)
    assert out.q_target.shape == (29,) and out.kp.shape == (29,) and out.kd.shape == (29,)
    legs = [M.BODY_INDEX[n] for n in c.lower.desc["leg_joint_names"]]
    assert np.allclose(out.q_target[legs], direct["joint_pos"][0], atol=0)
    assert np.allclose(out.kp[legs], direct["joint_pos_kp_gains"][0])
    # history rolled: internal state == graph outputs, and differs from the initial values
    for k in c.lower.state:
        assert np.array_equal(c.lower.state[k], direct[k[:-3] + "_out"])
    assert not np.array_equal(c.lower.state["h_policy_velocity_height_commands_in"],
                              c.lower.init_state["h_policy_velocity_height_commands_in"])
    # two fresh controllers give bit-identical outputs
    c2 = W.G1WholeBodyController("agile", history_init="exported")
    assert np.array_equal(c2.step(W.BaseCommand(vx=0.3), s).q_target, out.q_target)


@need_agile
def test_agile_zero_command_targets_stay_near_default_open_loop():
    """Open-loop sanity only (the state does not respond to the targets): with zero command and the robot frozen in
    the default pose, leg targets stay inside URDF limits and within 0.5 rad of the default pose for 1 s. The closed-loop
    standing check is the Isaac run (tools/g1/wbc_physics_check.py)."""
    m = M.default_model()
    lo, hi = m.limits(M.BODY_JOINTS)
    for init in ("state", "exported"):
        c = W.G1WholeBodyController("agile", history_init=init)
        s = _standing_state(c)
        legs = [M.BODY_INDEX[n] for n in M.LEG_JOINTS]
        for _ in range(50):
            out = c.step(W.BaseCommand(), s)
            assert np.all(out.q_target[legs] >= lo[legs]) and np.all(out.q_target[legs] <= hi[legs])
            assert np.abs(out.q_target[legs] - c.lower.default_q[legs]).max() < 0.5
        up = c.upper_idx
        assert np.allclose(out.q_target[up], c.lower.default_q[up])            # hold mode leaves the upper body alone


@need_agile
def test_agile_history_priming_fills_slots_from_first_observation():
    c = W.G1WholeBodyController("agile", history_init="state")
    s = _standing_state(c)
    c.step(W.BaseCommand(vx=0.2), s)
    st = c.lower.state
    assert np.allclose(st["h_policy_velocity_height_commands_in"][:, 0], [0.2, 0, 0, 0.72])
    assert np.allclose(st["h_policy_projected_gravity_in"][:, 0], [0, 0, -1])
    assert np.allclose(st["h_policy_joint_pos_in"], 0, atol=1e-7)              # stored relative to the default pose
    assert np.allclose(st["h_policy_actions_in"][:-1], 0)


@need_agile
def test_upper_body_joint_mode_rate_limited_and_clamped():
    c = W.G1WholeBodyController("agile", arm_max_speed=2.0)
    s = _standing_state(c)
    i = M.BODY_INDEX["left_elbow_joint"]
    out = c.step(W.BaseCommand(), s, W.UpperBodyCommand("joint", {"left_elbow_joint": 10.0}))
    assert out.q_target[i] == pytest.approx(2.0 * 0.02)
    for _ in range(100):
        out = c.step(W.BaseCommand(), s, W.UpperBodyCommand("hold"))
    assert out.q_target[i] == pytest.approx(M.default_model().joints["left_elbow_joint"].upper)
    with pytest.raises(KeyError):
        c.step(W.BaseCommand(), s, W.UpperBodyCommand("joint", {"left_knee_joint": 0.3}))


@need_agile
def test_upper_body_ee_mode_reaches_pose():
    c = W.G1WholeBodyController("agile", arm_max_speed=3.0)
    s = _standing_state(c)
    ik = ArmIK("right")
    target = ik.fk(np.array([-0.4, -0.2, 0.1, 1.0, 0.2, 0.1, 0.0]))
    for _ in range(60):
        out = c.step(W.BaseCommand(), s, W.UpperBodyCommand("ee", right_pose=target, right_hand="pinch"))
    err = np.linalg.norm(c.wrist_pose("right", out.q_target)[:3, 3] - target[:3, 3])
    assert err < 3e-3
    assert out.hand_targets["right_index_proximal_joint"] == pytest.approx(0.7 * 1.4661)
    legs = [M.BODY_INDEX[n] for n in M.LEG_JOINTS]
    arms = [M.BODY_INDEX[n] for n in M.ARM_JOINTS["right"]]
    assert np.all(out.tau_ff[legs] == 0) and np.abs(out.tau_ff[arms]).max() > 0.5


@need_gr00t
def test_gr00t_obs_contract_and_policy_switch():
    c = W.G1WholeBodyController("gr00t")
    s = _standing_state(c)
    assert c.upper_names == M.ARM_JOINTS["left"] + M.ARM_JOINTS["right"]
    out = c.step(W.BaseCommand(), s)
    assert out.info["gr00t_policy"] == "balance"
    o = c.lower.obs()
    assert o.shape == (1, 516)
    last = o[0, -86:]
    assert last[3] == pytest.approx(0.74) and last[10:13] == pytest.approx([0, 0, -1])
    assert np.allclose(last[13:42], 0) and np.allclose(o[0, :86], 0)            # standing at defaults; oldest slot zero
    a1 = c.lower.action.copy()
    out = c.step(W.BaseCommand(vx=0.4), s)
    assert out.info["gr00t_policy"] == "walk"
    assert np.allclose(c.lower.history[-1][71:86], a1)                         # last action fed back
    assert np.allclose(c.lower.history[-2], last)                               # history shifted by one
    assert c.lower.obs()[0, -86:][0] == pytest.approx(0.8)                       # vx * cmd_scale 2.0
    g = c.lower.walk
    direct = g({g.inputs[0]: c.lower.obs()})[g.outputs[0]].reshape(-1)
    assert np.allclose(c.lower.action, direct)


def test_quat_rotate_inverse_gravity():
    q = matrix_to_quat_xyzw(M.rpy_matrix(0.0, 0.3, 0.0))
    g = W.quat_xyzw_rotate_inverse(q, (0, 0, -1.0)) if W else None
    if g is not None:
        assert g == pytest.approx(M.rpy_matrix(0.0, 0.3, 0.0).T @ np.array([0, 0, -1.0]))
