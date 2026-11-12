import json, sys, numpy as np
ROOT = "/home/digital-twin-admin/Dhruv/xarm_bimanual"; sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/tools/envs")
def main():
    from crossbot.datagen import config, randomize, world as W
    from crossbot.datagen.curobo_service import PlannerService
    import coffee_station as cs
    geo = randomize.station_geometry(); geo["stand"] = cs.stand_pose(json.load(open(ROOT + "/setup.json")))
    svc = PlannerService()
    home = [0.0, -0.6, 0.0, 1.0, 0.0, 1.6, 0.0]
    f = svc.fk("left", home); g = {"pos": [f["pos"][0], f["pos"][1] - 0.05, f["pos"][2] - 0.05], "quat": f["quat"]}
    def run(name, obs, other):
        r = svc.mp
        svc.mp.update_world(svc._scene("left", obs, other))
        res = svc.mp.plan_pose(svc._goal("left", [g]), svc._js(home), max_attempts=4)
        print(name, "success", bool(res.success.any()) if res is not None else None, "status", getattr(res, "status", None), flush=True)
        if res is not None:
            for k in ("valid_query", "debug_info"):
                if hasattr(res, k): print("  ", k, getattr(res, k))
    run("empty", [], None)
    run("table", W.static_obstacles(geo)[:1], None)
    run("static", W.static_obstacles(geo), None)
    run("static+other", W.static_obstacles(geo), svc.spheres("right", home))
    # self collision / validity of home
    try:
        from curobo.types import JointState
        st = svc.mp.compute_kinematics(svc._js(home))
        print("spheres", st.robot_spheres.shape, "min z (base frame)", float(st.robot_spheres[..., 2].min()))
    except Exception as e: print("kin", e)
    for o in W.static_obstacles(geo): print(o["name"], [round(v,3) for v in o["pos"]], [round(v,3) for v in o["dims"]])
    print("left spheres world min z", min(s[2]-s[3] for s in svc.spheres("left", home)))
if __name__ == "__main__":
    main()
