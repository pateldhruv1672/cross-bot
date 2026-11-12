import json, sys, numpy as np, torch
ROOT = "/home/digital-twin-admin/Dhruv/xarm_bimanual"; sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/tools/envs")
def main():
    from crossbot.datagen.curobo_service import PlannerService
    for scc in (False, True):
        svc = PlannerService(self_collision_check=scc)
        print("self_collision", scc, "joints", svc.joint_names, flush=True)
        home = [0.0, -0.6, 0.0, 1.0, 0.0, 1.6, 0.0]
        f = svc.fk("left", home); g = {"pos": [f["pos"][0], f["pos"][1] - 0.05, f["pos"][2] - 0.05], "quat": f["quat"]}
        svc.mp.update_world(svc._scene("left", [], None))
        ik = svc.mp.ik_solver.solve_pose(svc._goal("left", [g]), current_state=svc._js(home)) if hasattr(svc.mp, "ik_solver") else None
        if ik is not None:
            print(" ik success", ik.success.flatten().tolist()[:4], "pos_err", getattr(ik, "position_error", None) if getattr(ik,"position_error",None) is None else ik.position_error.flatten()[:4].tolist(),
                  "rot_err", None if getattr(ik,"rotation_error",None) is None else ik.rotation_error.flatten()[:4].tolist(), flush=True)
            for k in ("feasible", "status", "debug_info"):
                if hasattr(ik, k): print("  ", k, getattr(ik, k) if not torch.is_tensor(getattr(ik,k)) else getattr(ik,k).flatten()[:8].tolist())
        res = svc.mp.plan_pose(svc._goal("left", [g]), svc._js(home), max_attempts=4)
        print(" plan", None if res is None else bool(res.success.any()), flush=True)
        del svc; torch.cuda.empty_cache()
if __name__ == "__main__":
    main()
