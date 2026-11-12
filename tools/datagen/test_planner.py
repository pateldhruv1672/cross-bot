def main():
    import json, math, sys, time
    ROOT = "/home/digital-twin-admin/Dhruv/xarm_bimanual"; sys.path.insert(0, ROOT)
    from crossbot.datagen import config, randomize, world as W
    from crossbot.datagen.curobo_service import PlannerService
    c = config.load(); S = randomize.SceneSampler(c); geo = S.geo
    import coffee_station as cs
    geo["stand"] = cs.stand_pose(json.load(open(ROOT + "/setup.json")))
    svc = PlannerService(); print("warmup", round(svc.warmup_s, 1), "s", flush=True)
    home = [0.0, -0.6, 0.0, 1.0, 0.0, 1.6, 0.0]
    print("fk left home", svc.fk("left", home)); print("fk right home", svc.fk("right", home))
    obs = W.static_obstacles(geo)
    res = {}
    # 1. press: pre-press 6 cm above each button, then straight down 13 mm
    for b, p in geo["machine"]["features"]["buttons"].items():
        for side in ("left", "right"):
            t = time.time(); pre = {"pos": [p[0], p[1], p[2] + 0.06], "quat": W.down_quat(0.0)}
            r = svc.plan_pose(side, home, pre, obs, other_spheres=svc.spheres("right" if side == "left" else "left", home))
            ok2 = None
            if r["success"]:
                q1 = r["traj"]["q"][-1]
                r2 = svc.plan_waypoints(side, q1, [{"pos": [p[0], p[1], p[2] + 0.005], "quat": W.down_quat(0.0)}], obs)
                ok2 = r2["success"]
            res[f"press_{b}_{side}"] = (r["success"], ok2, round(time.time() - t, 2), len(r.get("traj", {}).get("q", [])))
            print(f"press {b} {side}", res[f"press_{b}_{side}"], r.get("status"), flush=True)
    # 2. grasp: sampled cup scenes
    jobs = [j for j in config.jobs(c) if j.task == "cup_place"][:6]
    for j in jobs:
        sc = S.sample(j)
        if "error" in sc: continue
        o = sc["objects"][0]; others = [W.object_box(x) for x in sc["objects"][1:]] + W.fixture_obstacles(sc)
        for side in ("left", "right"):
            t = time.time()
            r = svc.plan_grasp(side, home, W.grasp_candidates(o), obs + others, other_spheres=svc.spheres("right" if side == "left" else "left", home))
            print("grasp", j.name, o["family"], [round(v, 3) for v in o["pos"]], side, r["success"], r.get("status"), round(time.time() - t, 2),
                  {k: len(r[k]["q"]) for k in ("approach", "grasp", "lift") if r.get(k)}, flush=True)


if __name__ == '__main__':
    main()
