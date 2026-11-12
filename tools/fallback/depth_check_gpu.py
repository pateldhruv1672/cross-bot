"""Bounded GPU validation of crossbot.fallback.curobo_depth.depth_check on real cuRobo (planner only, synthetic depth).
No Isaac, no robot, no motion. Runs in-process (its own PlannerService instance); the shared :18733 datagen service has no
depth ops and is not touched. Output: runs/fallback/depth_check_gpu.json.

Experiments (all collision results come from cuRobo's own SceneCollision kernel via depth_check, not from a fake):
  E1 other arm: a right-arm configuration that is clear of the depth world but whose spheres overlap the left arm's
     spheres at a chosen left configuration: depth_check(other_q=None) vs depth_check(other_q=q_left).
  E2 attachment: a right-arm configuration with the TCP a few cm above the synthetic table and a held box extending
     below the TCP into the table: depth_check(attach=None) vs depth_check(attach=box).
  E4 attach -> no attach -> attach sequence through depth_check (the order place() uses around release).
  E3 finger links near a carved target: TCP descended to grasp depth over a carved cup on the table; record cost and
     which spheres (near the TCP = finger/gripper region, by distance) carry it.
"""
import json, math, sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

OUT = {"synthetic": True, "motion_executed": False, "isaac": False, "service": "in-process PlannerService + curobo_depth.install"}


def main():
    from curobo import runtime
    runtime.torch_compile = False
    from crossbot.fallback.curobo_depth import make_service
    from crossbot.hal.contract import XARM7_LIMITS_RAD
    t0 = time.time()
    base_z = None
    import crossbot.datagen.curobo_service as cs
    setup = json.loads((cs.ROOT / "setup.json").read_text())
    bases = cs.arm_bases(setup)
    base_z = float(bases["right"][2, 3])
    table_z = float(setup["table"]["top_height"])
    OUT["bases_world"] = {s: T[:3, 3].round(4).tolist() for s, T in bases.items()}
    OUT["table_top_z"] = table_z
    svc = make_service(dict(center=(0.0, 0.0, table_z + 0.45), extent=(2.0, 1.6, 1.0)))
    OUT["planner_ready_s"] = round(time.time() - t0, 1)
    L = np.asarray(XARM7_LIMITS_RAD, float)
    rng = np.random.default_rng(0)

    # synthetic top-down depth: table plane at table_z plus a cup-sized box at (cx, cy)
    w, h = 160, 120; K = np.array([[110., 0, w / 2], [0, 110., h / 2], [0, 0, 1.]])
    cam_z = table_z + 1.3
    T = np.diag([1., -1., -1., 1.]); T[:3, 3] = [0.0, 0.0, cam_z]
    v, u = np.mgrid[:h, :w]
    depth = np.full((h, w), cam_z - table_z, np.float32)
    cup = np.array([0.0, -0.10, table_z + 0.05]); cup_ext = np.array([0.08, 0.08, 0.10])
    X = (u - K[0, 2]) / K[0, 0]; Y = (v - K[1, 2]) / K[1, 1]
    # pixels whose ray hits the cup top (z = table + 0.10): world x = X*d, world y = -Y*d at depth d
    d_top = cam_z - (table_z + cup_ext[2])
    xw, yw = X * d_top, -Y * d_top
    on_cup = (np.abs(xw - cup[0]) < cup_ext[0] / 2) & (np.abs(yw - cup[1]) < cup_ext[1] / 2)
    depth[on_cup] = d_top
    q_home = [0.0, -0.6, 0.0, 1.0, 0.0, 1.6, 0.0]
    frames = [dict(sensor="synthetic_rgbd", stamp=1.0, clock="synthetic", depth_m=depth, K=K, T_world_optical=T)]

    def world(carve=None):
        return svc.depth_update(frames, {"left": q_home, "right": q_home}, carve or [], world_id=f"gpu_check_{time.time_ns()}")

    w0 = world(); OUT["world"] = w0

    def spheres(side, q):
        s = np.asarray(svc.spheres(side, q), float)
        return s[s[:, 3] > 0]

    def chk(side, q, other_q=None, attach=None):
        r = svc.depth_check(side, [list(q)], other_q=other_q, attach=attach)
        r.pop("world", None)
        return r

    def rand_q():
        return (L[:, 0] + rng.random(7) * (L[:, 1] - L[:, 0])).tolist()

    # ---- E1: other-arm coverage
    e1 = {"tried": 0}
    try:
        q_left = q_home
        S_l = spheres("left", q_left)
        for _ in range(4000):
            q = rand_q(); e1["tried"] += 1
            S_r = spheres("right", q)
            dmin = min(np.linalg.norm(S_r[:, None, :3] - S_l[None, :, :3], axis=-1).ravel() -
                       (S_r[:, None, 3] + S_l[None, :, 3]).ravel())
            if dmin > -0.02:                     # want a clear overlap of >= 2 cm between arms
                continue
            alone = chk("right", q)
            if alone.get("collision"):           # must be clear of the depth world on its own
                continue
            e1.update(q_right=[round(x, 4) for x in q], q_left=q_left, arm_overlap_m=round(float(dmin), 4),
                      without_other_arm=alone, with_other_arm=chk("right", q, other_q=q_left))
            break
    except Exception:
        e1["error"] = traceback.format_exc()[-1500:]
    OUT["E1_other_arm"] = e1

    # ---- E2: attachment coverage (TCP 6-12 cm above the table, box extends 15 cm down from the TCP)
    e2 = {"tried": 0}
    try:
        for _ in range(6000):
            q = rand_q(); e2["tried"] += 1
            fk = svc.fk("right", q); p = np.asarray(fk["pos"])
            # away from the arm bases (y = 0.387): the self-filter at q_home removes table points around each base
            if not (table_z + 0.06 < p[2] < table_z + 0.12) or abs(p[0]) > 0.3 or not (-0.4 < p[1] < 0.1):
                continue
            alone = chk("right", q)
            if alone.get("collision"):
                continue
            # cup-sized box hanging 3-13 cm below the TCP: its bottom is >= 1 cm inside the table for TCP z < table + 0.12
            box = {"box": {"name": "held_right", "pos": [p[0], p[1], p[2] - 0.08], "quat": [1, 0, 0, 0], "dims": [0.08, 0.08, 0.10]}}
            tall = {"box": {"name": "held_right", "pos": [p[0], p[1], p[2] - 0.075], "quat": [1, 0, 0, 0], "dims": [0.06, 0.06, 0.15]}}
            n0 = int(svc.mp.compute_kinematics(svc._js(q)).robot_spheres.reshape(-1, 4).shape[0])
            with_box = chk("right", q, attach=box)
            try:
                e2["tall_box_via_depth_check"] = chk("right", q, attach=tall)
            except Exception as e:
                e2["tall_box_via_depth_check"] = {"error": str(e)[:240]}
            st = svc.mp.compute_kinematics(svc._js(q)).robot_spheres.reshape(-1, 4)
            att_r = st[:, 3].detach().cpu().numpy()
            small = {"box": {"name": "held_right", "pos": [p[0], p[1], p[2] + 0.02], "quat": [1, 0, 0, 0], "dims": [0.03, 0.03, 0.03]}}
            e2.update(q_right=[round(x, 4) for x in q], tcp=np.round(p, 4).tolist(), without_attach=alone, with_attach=with_box,
                      attach_clear_of_table=chk("right", q, attach=small), n_robot_spheres=n0,
                      n_active_spheres_after_attach=int((att_r > 0).sum()))
            break
    except Exception:
        e2["error"] = traceback.format_exc()[-1500:]
    OUT["E2_attachment"] = e2

    # ---- E4: attach -> no-attach sequence through depth_check (the order the place() retreat uses after release)
    e4 = {}
    try:
        q = e2.get("q_right") or q_home
        p = np.asarray(svc.fk("right", q)["pos"])
        box = {"box": {"name": "held_right", "pos": [p[0], p[1], p[2] - 0.08], "quat": [1, 0, 0, 0], "dims": [0.08, 0.08, 0.10]}}
        e4["attached"] = chk("right", q, attach=box)
        e4["then_unattached"] = chk("right", q)
        e4["then_attached_again"] = chk("right", q, attach=box)
    except Exception:
        e4["error"] = traceback.format_exc()[-800:]
    OUT["E4_attach_detach_sequence"] = e4

    # ---- E3: finger links at grasp depth over the carved cup (top-down tool)
    e3 = {}
    try:
        margin = 0.015
        carve = [{"min": (cup - cup_ext / 2 - margin).tolist(), "max": (cup + cup_ext / 2 + margin).tolist()}]
        e3["world"] = world(carve)
        top = cup[2] + cup_ext[2] / 2
        res = {}
        for name, z in (("pregrasp_10cm", top - 0.03 + 0.10), ("grasp_depth", top - 0.03), ("grasp_minus_2cm", top - 0.05)):
            goal = {"pos": [cup[0], cup[1], z], "quat": [0.0, 1.0, 0.0, 0.0]}
            r = svc.depth_plan_pose(side="right", q_start=q_home, goal=goal, other_q=q_home, max_attempts=4)
            entry = {"plan_success": bool(r.get("success")), "status": str(r.get("status"))}
            if r.get("traj"):
                qf = r["traj"]["q"][-1]
                entry["final_check"] = chk("right", qf, other_q=q_home)
                st = svc.mp.compute_kinematics(svc._js(qf))
                S = st.robot_spheres.reshape(-1, 4).detach().cpu().numpy()
                Sw = (svc.base["right"][:3, :3] @ S[:, :3].T).T + svc.base["right"][:3, 3]
                tcp = np.asarray(svc.fk("right", qf)["pos"])
                near = np.linalg.norm(Sw - tcp, axis=1) < 0.08
                entry["tcp"] = np.round(tcp, 4).tolist()
                entry["finger_region_spheres"] = int(near.sum())
                entry["lowest_finger_sphere_bottom_z"] = round(float((Sw[near, 2] - S[near, 3]).min()), 4) if near.any() else None
                entry["table_z"] = table_z
            res[name] = entry
        e3["poses"] = res
    except Exception:
        e3["error"] = traceback.format_exc()[-1500:]
    OUT["E3_finger_links"] = e3
    OUT["wall_s"] = round(time.time() - t0, 1)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT["fatal"] = traceback.format_exc()[-3000:]
    Path("runs/fallback").mkdir(parents=True, exist_ok=True)
    Path("runs/fallback/depth_check_gpu.json").write_text(json.dumps(OUT, indent=2, default=str))
    print(json.dumps(OUT, default=str)[:6000])
