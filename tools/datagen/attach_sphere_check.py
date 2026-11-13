"""Attached-object sphere cap on the real cuRobo (GPU, in-process PlannerService; the shared :18733 service is not used).

No Isaac, no robot, no motion. Held configuration: left arm during the hold of the D00864 full-cup lift/hold diagnostic
(laptop runs/cup_asset/lift_hold_v1/..._lift_hold_full, hold step 5). Boxes: open cup, lidded cup, lid, and the
6x6x15 cm box from the fallback round-6 finding.

    ~/Dhruv/envs/curobo/bin/python tools/datagen/attach_sphere_check.py --state state.json --out out.json
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from crossbot.datagen.curobo_service import PlannerService, attach_capped, ATTACHED_LINK

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    S = json.loads(Path(a.state).read_text())
    svc = PlannerService()
    cup = np.array(S["cup_pose"]["pos"]); tcp = np.array(S["tcpL"])
    PAD = 0.005
    boxes = {
        "d00864_open_cup": [0.0751 + PAD, 0.0751 + PAD, 0.1002 + PAD],
        "d00864_lidded_cup": [0.0812 + PAD, 0.0812 + PAD, 0.1114 + PAD],
        "d00864_lid": [0.0812 + PAD, 0.0812 + PAD, 0.0181 + PAD],
        "fallback_6x6x15": [0.06, 0.06, 0.15],
    }
    res = {"state_source": "lift_hold_full hold step 5 (left arm)", "motion_executed": False, "isaac": False, "boxes": {}}
    mgr = svc.mp.attachment_manager


    def coverage(sph, dims, n=4000, seed=0):
        """Fraction of points sampled on the box surface (obstacle frame, centred) inside at least one fitted sphere."""
        rng = np.random.default_rng(seed); d = np.array(dims) / 2; pts = rng.uniform(-d, d, (n, 3)); ax = rng.integers(0, 3, n)
        pts[np.arange(n), ax] = np.where(rng.random(n) < 0.5, -d[ax], d[ax])
        c = sph[:, :3]; r = sph[:, 3]
        dist = np.linalg.norm(pts[:, None, :] - c[None], axis=2) - r[None]
        return float((dist.min(1) <= 0).mean()), float(np.maximum(dist.min(1), 0).max())


    for name, dims in boxes.items():
        h = dims[2]; centre = [cup[0], cup[1], cup[2] - 0.0 + h / 2] if name != "d00864_lid" else [tcp[0], tcp[1], tcp[2] - 0.01]
        box = {"name": "carried", "dims": dims, "pos": centre, "quat": [1, 0, 0, 0]}
        row = {"dims": dims}
        svc.mp.update_world(svc._scene("left", [box], None))
        obs = svc.mp.scene_collision_checker.scene_model if hasattr(svc.mp, "scene_collision_checker") else None
        # 1) automatic fit (num_spheres=None): reproduce the overflow
        try:
            model = mgr._scene_collision.scene_model; model = model[0] if isinstance(model, list) else model
            o = model.get_obstacle("carried")
            auto = mgr.fit_spheres([o], num_spheres=None)
            row["auto_fit_spheres"] = int(auto.shape[0])
        except Exception as ex:
            row["auto_fit_error"] = str(ex)[:200]
        # 2) capped attach via the service path, then a short plan (5 cm up) carrying it
        try:
            t0 = time.time(); info = attach_capped(mgr, svc._js(S["qL"]), "carried"); row["attach"] = info; row["attach_s"] = round(time.time() - t0, 2)
            svc._attached = True
            sph = mgr.fit_spheres([o], num_spheres=info["requested"]).cpu().numpy()
            # fit_spheres returns spheres at the obstacle's pose in the planning frame: express them in the box frame
            p = np.array(getattr(o, "pose", [0, 0, 0, 1, 0, 0, 0]), float); w, x, y, z = p[3:7]
            Rm = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
            loc = sph.copy(); loc[:, :3] = (sph[:, :3] - p[:3]) @ Rm
            cov, gap = coverage(loc, dims); row["surface_coverage"] = round(cov, 4); row["max_uncovered_gap_mm"] = round(gap * 1000, 2)
            row["sphere_count_coverage_fit"] = int(len(sph))
            row["sphere_radii_mm"] = [round(float(x) * 1000, 1) for x in sorted(sph[:, 3])]
            fk = svc.fk("left", S["qL"])
            goal = {"pos": [fk["pos"][0], fk["pos"][1], fk["pos"][2] + 0.05], "quat": fk["quat"]}
            r = svc.plan_pose("left", S["qL"], goal, [], None, attach={"box": box})
            row["plan_up_5cm_with_attach"] = {"success": bool(r.get("success")), "status": str(r.get("status")), "attach": getattr(svc, "last_attach", None)}
        except Exception as ex:
            row["attach_error"] = str(ex)[:300]
        try:
            mgr.detach(); svc._attached = False
        except Exception:
            pass
        res["boxes"][name] = row; print(name, json.dumps(row)[:600], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1)); print("ATTACH_CHECK_DONE")


if __name__ == "__main__":
    main()
