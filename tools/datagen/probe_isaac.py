"""Isaac probe for the datagen task layer: build the station, run ONE cuRobo-planned physical grasp + lift, measure
physics/render throughput and memory. Needs the planner service running (tools/datagen/run_planner.sh).

    ./isaac.sh tools/datagen/probe_isaac.py --headless --job cup_place:table_to_spout:0
Writes runs/datagen_probe/report.json and a few RGB frames.
"""
import argparse, json, math, os, sys, time, traceback
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--headless", action="store_true"); ap.add_argument("--job", default="cup_place:table_to_spout:0")
ap.add_argument("--port", type=int, default=18733); ap.add_argument("--planner-host", default="127.0.0.1"); ap.add_argument("--cameras", action="store_true")
a, _ = ap.parse_known_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": a.headless, "width": 1280, "height": 720})
import numpy as np, omni.usd, omni.timeline
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "envs"))
OUT = ROOT / "runs" / "datagen_probe"; OUT.mkdir(parents=True, exist_ok=True)
rep = {"job": a.job}
def rss_gb():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 2**30, 2)
    except Exception:
        return None
try:
    import scene, controller as C
    from envs.tasks.coffee_station_task import CoffeeStationTask
    from crossbot.datagen import config, randomize, world as W
    from crossbot.datagen.planner_client import Planner
    import coffee_station as cs
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.core.rendering_manager import RenderingManager
    cfg = config.load(); S = randomize.SceneSampler(cfg); geo = S.geo; geo["stand"] = cs.stand_pose(scene.SETUP)
    task, var, idx = a.job.split(":")
    job = next(j for j in config.jobs(cfg) if j.task == task and j.variant == var and j.index == int(idx))
    sc = S.sample(job)
    for att in range(1, 6):
        if "error" not in sc: break
        job = config.Job(job.task, job.variant, job.index, job.split, attempt=att); sc = S.sample(job)
    rep["scene"] = {"seed": job.seed, "goal": sc["goal"], "objects": [(o["family"], [round(v, 3) for v in o["pos"]]) for o in sc["objects"]], "instruction": sc["instruction"]}
    stage = omni.usd.get_context().get_stage()
    T = CoffeeStationTask(stage); arms = T.build(geo); T.reset(sc)
    rigs = {}
    if a.cameras:
        from d435i_rig import D435iRig
        for i, (n, (pp, pos, q)) in enumerate(scene.camera_poses().items()):
            rigs[n] = D435iRig(stage, f"{pp}/d435i_{n}", pos, q, fps=15, seed=100 + i)
    rep["finger_prims"] = T.finger_prims; rep["rss_after_build_gb"] = rss_gb()
    from isaacsim.core.experimental.prims import Articulation, XformPrim
    tl = omni.timeline.get_timeline_interface(); tl.play()
    for _ in range(5): app.update()
    rep["physics_dt"] = SimulationManager.get_physics_dt()      # 1/120 from scene.build (setup.json rates)
    ctl = {s: C.ArmController(Articulation(p), XformPrim(f"{p}/gripper/xarm_gripper_base_link")) for s, p in arms.items()}
    rep["dof_names"] = list(ctl["left"].a.dof_names)
    home = [0.0, -0.6, 0.0, 1.0, 0.0, 1.6, 0.0]
    # settle to home
    def step(n=1, targets=None):
        for _ in range(n):
            if targets:
                for s, (qa, g) in targets.items(): ctl[s].apply(qa, g)
            SimulationManager.step(steps=1)
    rep["settle"] = []
    for k in range(4):
        t0 = time.time(); step(120, {s: (home, C.GRIPPER_OPEN) for s in ctl})
        rep["settle"].append({"t_sim": (k + 1) * 1.0, "steps_per_s": round(120 / (time.time() - t0), 1),
                              "err": {s: [round(float(v), 3) for v in (ctl[s].q()[ctl[s].arm_idx] - home)] for s in ctl}})
        print("SETTLE", rep["settle"][-1], flush=True)
    rep["physics_steps_per_s"] = rep["settle"][-1]["steps_per_s"]
    RenderingManager.render()
    qnow = {s: ctl[s].q()[ctl[s].arm_idx].tolist() for s in ctl}
    rep["home_err_rad"] = {s: float(np.abs(np.array(qnow[s]) - home).max()) for s in ctl}
    pl = Planner(a.port, a.planner_host)
    side = sc["goal"]["arm"] or "left"
    o = sc["objects"][0]
    obs = W.static_obstacles(geo) + W.fixture_obstacles(sc) + [W.object_box(x) for x in sc["objects"][1:]]
    other = "right" if side == "left" else "left"
    t = time.time()
    r = pl.plan_grasp(side=side, q_start=qnow[side], grasps=W.grasp_candidates(o), obstacles=obs, other_spheres=pl.spheres(side=other, q=qnow[other]))
    rep["plan"] = {"success": r.get("success"), "status": r.get("status"), "s": round(time.time() - t, 2), "error": r.get("error"), "len": {k: len(r[k]["q"]) for k in ("approach", "grasp", "lift") if r.get(k)}}
    print("PLAN", rep["plan"], flush=True)
    path = f"/World/Task/{o['id']}"
    z0 = T.body_pose(path)["pos"][2]
    def run_traj(tr, grip):
        q = np.array(tr["q"]); dt = tr["dt"]; n = max(1, int(round(dt * 120)))
        for k in range(len(q)):
            nxt = q[min(k + 1, len(q) - 1)]
            for i in range(n):
                step(1, {side: (q[k] + (nxt - q[k]) * (i + 1) / n, grip), other: (qnow[other], C.GRIPPER_OPEN)})
    if r.get("success"):
        run_traj(r["approach"], C.GRIPPER_OPEN); run_traj(r["grasp"], C.GRIPPER_OPEN)
        qg = np.array(r["grasp"]["q"][-1])
        tcp, _, _ = ctl[side].tcp_pose(); rep["tcp_at_grasp"] = [round(float(v), 4) for v in tcp]; rep["grasp_target"] = W.grasp_candidates(o)[0]["pos"]
        for i in range(90):                       # close over 0.75 s
            step(1, {side: (qg, C.GRIPPER_CLOSED * min(1.0, (i + 1) / 60)), other: (qnow[other], C.GRIPPER_OPEN)})
        rep["gripper_drive_after_close"] = float(ctl[side].q()[ctl[side].grip_idx[0]])
        run_traj(r["lift"], C.GRIPPER_CLOSED)
        step(120, {side: (np.array(r["lift"]["q"][-1]), C.GRIPPER_CLOSED), other: (qnow[other], C.GRIPPER_OPEN)})
        z1 = T.body_pose(path)["pos"][2]; tcp1, _, _ = ctl[side].tcp_pose()
        rep["object_lift_m"] = round(z1 - z0, 4); rep["tcp_lift_m"] = round(float(tcp1[2]) - rep["tcp_at_grasp"][2], 4)
        rep["grasp_held"] = bool(z1 - z0 > 0.05)
    # render timing
    t = time.time()
    for _ in range(10): RenderingManager.render()
    rep["render_s"] = round((time.time() - t) / 10, 3)
    if rigs:
        fr = {n: rg.fetch() for n, rg in rigs.items()}
        rep["frames_ready"] = {n: f is not None for n, f in fr.items()}
        from PIL import Image
        for n, f in fr.items():
            if f is not None: Image.fromarray(f["rgb"]).save(OUT / f"{n}.png")
    rep["rss_end_gb"] = rss_gb()
except BaseException:
    rep["exception"] = traceback.format_exc()[-3000:]; traceback.print_exc()
finally:
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    print("PROBE_DONE", json.dumps({k: rep.get(k) for k in ("plan", "object_lift_m", "grasp_held", "physics_steps_per_s", "render_s", "rss_end_gb", "exception")}, default=str)[:3000], flush=True)
    os._exit(0)
