import numpy as np
import pytest

from crossbot.perception.capture_protocol import (ReachTolerance, ViewpointOps, pose_error, run_viewpoints,
                                                  sphere_box_signed, start_state_report, summarize,
                                                  joint_path, path_report, same_branch)


def T(pos, z_axis=(0, 0, 1)):
    z = np.asarray(z_axis, float); z /= np.linalg.norm(z)
    x = np.cross([0, 1, 0], z) if abs(z[1]) < 0.9 else np.cross([1, 0, 0], z); x /= np.linalg.norm(x)
    M = np.eye(4); M[:3, :3] = np.c_[x, np.cross(z, x), z]; M[:3, 3] = pos; return M


BOX = {"name": "machine", "pos": [0, 0, 0], "quat": [1, 0, 0, 0], "dims": [0.2, 0.2, 0.2]}


def test_sphere_box_signed_outside_inside_and_rotated():
    assert sphere_box_signed([0.2, 0, 0], 0.05, BOX) == pytest.approx(0.05)
    assert sphere_box_signed([0.05, 0, 0], 0.01, BOX) == pytest.approx(-0.06)
    rot = dict(BOX, quat=[np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)])       # 45 deg about z: corner along x
    assert sphere_box_signed([0.2, 0, 0], 0.0, rot) == pytest.approx(0.2 - 0.1 * np.sqrt(2), abs=1e-9)


def test_start_state_report_physical_padding_and_other_arm():
    clear = start_state_report([[0.2, 0, 0, 0.05]], [BOX])
    assert not clear["collides"] and not clear["start_in_padding"]
    pad = start_state_report([[0.153, 0, 0, 0.05]], [BOX], planner_pad=0.005)   # 3 mm clear, inside 5 mm padding
    assert not pad["collides"] and pad["start_in_padding"] and pad["padding_hits"] == ["machine"]
    hit = start_state_report([[0.13, 0, 0, 0.05]], [BOX])                        # 20 mm penetration
    assert hit["collides"] and hit["closest"] == "machine"
    arm = start_state_report([[1, 1, 1, 0.05]], [BOX], other_spheres=[[1.05, 1, 1, 0.05]])
    assert arm["collides"] and arm["closest"] == "other_arm"


def test_pose_error_ignores_roll():
    A = T([0, 0, 1]); B = A.copy(); B[:3, :2] = -B[:3, :2]                     # 180 deg roll about optical z
    assert pose_error(A, B) == pytest.approx((0.0, 0.0), abs=1e-9)
    C = T([0.01, 0, 1], z_axis=(np.sin(np.radians(5)), 0, np.cos(np.radians(5))))
    pe, ae = pose_error(A, C); assert pe == pytest.approx(0.01) and ae == pytest.approx(5.0, abs=1e-6)


class Sim:
    """Scripted harness: per viewpoint -> (home planned?, start spheres, plan ok, reached pose offset)."""
    def __init__(self, script):
        self.script = list(script); self.calls = []; self.recorded = []; self.cur = None

    def ops(self):
        def go_home():
            self.cur = self.script.pop(0); self.calls.append("home"); return self.cur["home_ok"]
        def reset_home():
            self.calls.append("reset")
        def start_state():
            return self.cur.get("arm", [[1, 1, 1, 0.05]]), [BOX], []
        def plan(vp):
            self.calls.append("plan")
            Tw = T(vp["pos"])
            return {"success": self.cur["plan_ok"], "status": "ok" if self.cur["plan_ok"] else "none", "roll": 0.0,
                    "T_want": Tw, "q_goal": np.zeros(7)} if self.cur["plan_ok"] else {"success": False, "status": "none"}
        def execute(p):
            self.calls.append("execute")
        def measured():
            Tm = T(np.asarray(self.cur["vp_pos"]) + self.cur["offset"]); return Tm, np.full(7, self.cur.get("jerr", 0.0))
        def record(vp, rec):
            self.recorded.append(vp["id"])
        return ViewpointOps(go_home, reset_home, start_state, plan, execute, measured, record)


def vp(i, pos=(0.5, 0.0, 1.0)):
    return {"id": f"v{i}", "pos": pos, "set": "train"}


def test_run_viewpoints_classifies_and_never_records_a_tracking_failure():
    script = [
        dict(home_ok=True, plan_ok=True, vp_pos=(0.5, 0, 1), offset=(0.0093, 0, 0)),     # 9.3 mm: recorded
        dict(home_ok=True, plan_ok=False, vp_pos=(0.5, 0, 1), offset=(0, 0, 0)),          # infeasible
        dict(home_ok=True, plan_ok=True, vp_pos=(0.5, 0, 1), offset=(0.537, 0, 0)),       # Phase A 537 mm miss
        dict(home_ok=False, plan_ok=True, vp_pos=(0.5, 0, 1), offset=(0, 0, 0),
             arm=[[0.13, 0, 0, 0.05]]),                                                     # stuck in machine after reset
        dict(home_ok=False, plan_ok=True, vp_pos=(0.5, 0, 1), offset=(0, 0, 0)),          # reset, then fine
        dict(home_ok=True, plan_ok=True, vp_pos=(0.5, 0, 1), offset=(0, 0, 0), jerr=0.2),  # joints off
    ]
    s = Sim(script); out = run_viewpoints([vp(i) for i in range(6)], s.ops())
    assert [r["outcome"] for r in out] == ["recorded", "infeasible_by_plan", "tracking_failure", "bad_start_state",
                                           "recorded", "tracking_failure"]
    assert s.recorded == ["v0", "v4"]                                   # the 537 mm miss is NOT recorded
    assert out[2]["reach"]["pos_err_m"] == pytest.approx(0.537)
    assert "plan" not in out[3] and s.calls.count("plan") == 5          # no planning from a colliding start
    assert out[3]["home"] == "harness_reset_unrecorded" and out[4]["home"] == "harness_reset_unrecorded"
    assert out[3]["harness_reset"]["evaluation_only"] is True and out[3]["harness_reset"]["deployment_recovery_evidence"] is False
    assert out[0]["home_attempt"] == {"ok": True} and out[3]["home_attempt"] == {"ok": False}
    sm = summarize(out)
    assert {k: sm[k] for k in ("recorded", "infeasible_by_plan", "bad_start_state", "tracking_failure", "home_failed", "n", "home_resets")} == \
        {"recorded": 2, "infeasible_by_plan": 1, "bad_start_state": 1, "tracking_failure": 2, "home_failed": 0, "n": 6, "home_resets": 2}
    assert sm["excluded_tracking_failure"] == ["v2", "v5"] and sm["harness_reset_viewpoints"] == ["v3", "v4"]
    assert sm["excluded_other"] == ["v1", "v3"]


def test_every_viewpoint_starts_from_home_and_no_substitution():
    script = [dict(home_ok=True, plan_ok=False, vp_pos=(0.5, 0, 1), offset=(0, 0, 0)) for _ in range(3)]
    s = Sim(script); out = run_viewpoints([vp(i) for i in range(3)], s.ops())
    assert s.calls == ["home", "plan"] * 3 and s.recorded == [] and [r["viewpoint_id"] for r in out] == ["v0", "v1", "v2"]


def test_infeasible_from_padding_start_is_flagged_confounded():
    script = [dict(home_ok=True, plan_ok=False, vp_pos=(0.5, 0, 1), offset=(0, 0, 0), arm=[[0.153, 0, 0, 0.05]])]
    out = run_viewpoints([vp(0)], Sim(script).ops())
    assert out[0]["outcome"] == "infeasible_by_plan" and out[0]["confounded_by_start_padding"] is True


def test_tolerances_are_pre_registered_defaults():
    t = ReachTolerance()
    assert (t.pos_m, t.axis_deg, t.joint_rad, t.penetration_m) == (0.020, 3.0, 0.05, 0.002)


def test_failed_reset_is_home_failed_and_logged_with_status():
    s = Sim([dict(home_ok=False, plan_ok=True, vp_pos=(0.5, 0, 1), offset=(0, 0, 0))])
    ops = s.ops()
    ops.go_home = lambda: (s.calls.append("home"), s.script and None, {"ok": False, "status": "none", "q_err_rad": 0.4})[-1]
    s.cur = s.script.pop(0)
    ops.reset_home = lambda: {"ok": False, "q_err_rad": 0.31}
    out = run_viewpoints([vp(0)], ops)
    assert out[0]["outcome"] == "home_failed" and "plan" not in out[0] and s.recorded == []
    assert out[0]["home_attempt"]["status"] == "none" and out[0]["harness_reset"]["q_err_rad"] == 0.31


HOME = np.array([0.0, -0.6, 0.0, 1.0, 0.0, 1.6, 0.0])


def fk_spheres(q):
    """Toy FK: one sphere per joint along a planar chain; enough to make the path check exercise geometry."""
    pts, p, a = [], np.zeros(3), 0.0
    for qi in q:
        a += qi; p = p + 0.1 * np.array([np.cos(a), np.sin(a), 0.0]); pts.append([*p, 0.02])
    return pts


def test_joint_home_ends_exactly_at_home_in_same_branch():
    q_far = HOME + np.array([1.2, -0.8, 2.5, -1.3, 3.0, -0.9, 1.7])          # a different branch (wrist flipped)
    qs = joint_path(q_far, HOME)
    assert np.array_equal(qs[-1], HOME) and np.allclose(qs[0], q_far)
    assert np.max(np.abs(np.diff(qs, axis=0))) <= 0.02 + 1e-12
    assert same_branch(qs[-1], HOME) and not same_branch(q_far, HOME)
    # a pose-equivalent but joint-different configuration is NOT accepted as home
    alt = HOME.copy(); alt[4] += 2 * np.pi
    assert not same_branch(alt, HOME)


def test_path_report_detects_a_colliding_waypoint_and_passes_a_clear_path():
    qs = joint_path(np.zeros(7), np.full(7, 0.3))
    assert path_report(qs, fk_spheres, [])["clear"]
    box = {"name": "machine", "pos": [0.35, 0.45, 0.0], "quat": [1, 0, 0, 0], "dims": [0.1, 0.1, 0.1]}
    hit = path_report(qs, fk_spheres, [box])
    assert not hit["clear"] and hit["closest"] == "machine" and 0 < hit["first_collision_index"] < len(qs)
