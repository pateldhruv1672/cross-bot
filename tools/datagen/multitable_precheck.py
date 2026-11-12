"""Planner reach precheck for multi-table machine layouts (no Isaac). For each candidate machine pose: static footprint
check, then arm A (the arm nearest the panel) must plan, from HOME with the other arm at HOME as obstacle,
  * every button: pre-press pose (6 cm stand-off) AND the straight stroke 6 mm past the cap (same calls as collect.run_press),
  * the cup slot: TCP side-grasp pose for a cup standing at the outlet target, reached diagonally (SPOUT_MIXES) via a
    pre-slot pose 13 cm back (cup itself not modelled; the expert re-plans with the cup at run time).
Writes one JSON line per candidate. Usage: python tools/datagen/multitable_precheck.py --port 18751 --out <json> [--n 60]"""
import argparse, json, math, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "envs")]
import numpy as np
from crossbot.datagen import multitable as M, world as W, randomize
from crossbot.datagen.planner_client import Planner
import coffee_station as cs

HOME = [0.0, -0.6, 0.0, 1.0, 0.0, 1.6, 0.0]
PRESS_OVERSHOOT_M = 0.006          # = collect.PRESS_OVERSHOOT_M
BUTTONS = ("power", "one_cup", "two_cups", "hot_water_steam", "rinse", "ground_coffee")


def press_ok(pl, geo, side, b, obs, osph):
    quats, pre, push = W.press_poses(geo["machine"]["features"], geo["machine"]["facing"], b, depth=PRESS_OVERSHOOT_M)
    quats = list(quats) + [W.qmul(q_, [0.0, 0.0, 0.0, 1.0]) for q_ in quats]; why = []
    for qd in quats:
        r1 = pl.plan_pose(side=side, q_start=HOME, goal={"pos": pre.tolist(), "quat": qd}, obstacles=obs, other_spheres=osph)
        if not r1.get("success"):
            why.append(str(r1.get("status") or r1.get("error"))[:60]); continue
        r2 = pl.plan_waypoints(side=side, q_start=list(r1["traj"]["q"][-1]), waypoints=[{"pos": push.tolist(), "quat": qd}], obstacles=obs, other_spheres=osph)
        if r2.get("success"):
            return True, None
        why.append("stroke " + str(r2.get("status") or r2.get("error"))[:60])
    return False, "; ".join(why[:3])


def slot_ok(pl, geo, side, obs, osph, cup_h=0.1002):
    f = geo["machine"]["features"]; spout = np.array(f["cup_place"][:2]); z0 = float(f["cup_place"][2])
    z = z0 + max(0.75 * cup_h, 0.066); why = []
    for mix in W.SPOUT_MIXES:
        d = W.spout_approach_dir(geo["machine"], geo["arm_bases"][side], spout, mix); th = math.atan2(d[1], d[0])
        q = W.side_quat(th); ins = np.array([spout[0], spout[1], z]); pre = ins - 0.13 * d
        r1 = pl.plan_pose(side=side, q_start=HOME, goal={"pos": pre.tolist(), "quat": q}, obstacles=obs, other_spheres=osph)
        if not r1.get("success"):
            why.append(f"{mix} pre " + str(r1.get("status"))[:50]); continue
        r2 = pl.plan_waypoints(side=side, q_start=list(r1["traj"]["q"][-1]), waypoints=[{"pos": ins.tolist(), "quat": q}], obstacles=obs, other_spheres=osph)
        if r2.get("success"):
            return True, list(mix)
        why.append(f"{mix} slide " + str(r2.get("status"))[:50])
    return False, "; ".join(why[:4])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=18751); ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=60); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--side", choices=["left", "right"], default="left")
    ap.add_argument("--poses", default="", help="explicit 'x,y,f;x,y,f' instead of sampled candidates")
    a = ap.parse_args(); pl = Planner(a.port, a.host)
    setup = json.loads(randomize.setup_path().read_text())
    poses = [tuple(float(v) for v in s.split(",")) for s in a.poses.split(";")] if a.poses else M.candidate_poses(a.seed, a.n, side=a.side)
    out = open(a.out, "w")
    for p in poses:
        t0 = time.time(); geo = M.table_geometry(*p); geo["stand"] = cs.stand_pose(setup)
        S = randomize.SceneSampler({"randomization": {}}, geo); side = S.arm_a(); other = "right" if side == "left" else "left"
        rec = {"pose": list(p), "arm_a": side, "footprint": M.footprint_check(geo)}
        if rec["footprint"]["ok"]:
            obs = W.static_obstacles(geo); osph = pl.spheres(side=other, q=HOME)
            rec["buttons"] = {}
            for b in BUTTONS:
                ok, why = press_ok(pl, geo, side, b, obs, osph); rec["buttons"][b] = {"ok": ok, "why": why}
            ok, info = slot_ok(pl, geo, side, obs, osph); rec["slot"] = {"ok": ok, "info": info}
            rec["feasible"] = all(v["ok"] for v in rec["buttons"].values()) and ok
        else:
            rec["feasible"] = False
        rec["s"] = round(time.time() - t0, 1)
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(json.dumps({k: rec[k] for k in ("pose", "feasible", "s")}), {b: v["ok"] for b, v in rec.get("buttons", {}).items()}, rec.get("slot"), flush=True)


if __name__ == "__main__":
    main()
