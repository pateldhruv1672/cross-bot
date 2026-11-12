"""Round 6 offline (no Isaac): can the lid stage still be planned with the held lid attached on every held segment?
Replays lid_v16's recorded states (right arm) for lift (support = table), carry, align (cup is an obstacle) and seat
(support = cup), 3 plans each, explicit 32-sphere lid model, align at LID_ALIGN_ABOVE_M, and reports the service gates.

    PYTHONPATH=.:tools/envs python tools/datagen/offline_lid_check.py --episode /tmp/lid_v16 --out /tmp/lid_check.json
"""
import argparse, ast, json, math, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "tools/envs")]
from crossbot.datagen import world as W, randomize, config, held_spheres as HS
import crossbot.datagen.curobo_service as CS
import coffee_station as cs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--episode", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    tree = ast.parse((ROOT / "tools/datagen/collect.py").read_text()); ns = {"np": np, "math": math}
    body = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == "support_under") or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("LID_FRAME_BASE", "LID_ALIGN_ABOVE_M") for t in n.targets))]
    exec(compile(ast.Module(body=body, type_ignores=[]), "c", "exec"), ns)
    ep = Path(a.episode); meta = json.loads((ep / "meta.json").read_text()); rows = [json.loads(l) for l in (ep / "steps.jsonl").read_text().splitlines() if l.strip()]
    sc = meta["scene"]; S = randomize.SceneSampler(config.load()); geo = S.geo; geo["stand"] = cs.stand_pose(randomize.load_setup())
    side, other = "right", "left"; cup_o = sc["objects"][0]; lid_d = next(o for o in sc["objects"] if o.get("role") == "lid")
    svc = CS.PlannerService(); out = {"episode": str(ep), "segments": {}}
    first = {}
    for r in rows:
        first.setdefault(r["phase"], r)

    def world(r):
        cup = dict(cup_o, pos=r["object_pose"]["pos"]); cup_box = W.object_box(cup, name="cup")
        others = [W.object_box(x) for x in sc["objects"] if x.get("role") == "distractor"]
        return W.static_obstacles(geo) + W.fixture_obstacles(sc) + others + [cup_box], cup_box

    def lid_held(r, support=()):
        p = r["lid"]["pose"]["pos"]; lo = dict(lid_d, pos=[p[0], p[1], p[2] + ns["LID_FRAME_BASE"]])
        lb = W.object_box(lo, name="carried"); lb["pos"] = [lo["pos"][0], lo["pos"][1], lo["pos"][2] + lb["dims"][2] / 2]
        S = HS.spheres_world(HS.lid_spheres(ns["LID_FRAME_BASE"]), r["lid"]["pose"]["pos"], r["lid"]["pose"]["quat"])
        return {"box": lb, "spheres": S, "support": list(support)}, lo

    def run(name, r, fn):
        obs, cup_box = world(r); q = r["arms"][side]["q"]; osph = svc.spheres(other, r["arms"][other]["q"])
        tcp = np.asarray(r["arms"][side]["tcp_pos"]); gq = r["arms"][side]["tcp_quat"]; res = []
        for k in range(3):
            rr = fn(obs, cup_box, q, osph, tcp, gq, r)
            res.append({"success": bool(rr.get("success")), "status": rr.get("status"), "gate": rr.get("gate"), "attach": rr.get("attach_info")})
        out["segments"][name] = {"step": r["i"], "runs": res}; print("SEG", name, [x["success"] for x in res], [str(x["status"])[:60] for x in res], flush=True)

    def lift(obs, cup_box, q, osph, tcp, gq, r):
        att, lo = lid_held(r); att["support"] = ns["support_under"](obs, lo["pos"][:2], lo["pos"][2])
        return svc.plan_waypoints(side=side, q_start=q, waypoints=[{"pos": (tcp + [0, 0, 0.06]).tolist(), "quat": gq}], obstacles=obs, other_spheres=osph, attach=att)

    def carry(obs, cup_box, q, osph, tcp, gq, r):
        att, lo = lid_held(r); lp = np.asarray(r["lid"]["pose"]["pos"]); cp = np.asarray(r["object_pose"]["pos"]); off0 = tcp - lp
        pre = cp + off0 + np.array([0, 0, ns["LID_ALIGN_ABOVE_M"] + 0.04])
        return svc.plan_pose(side=side, q_start=q, goal={"pos": pre.tolist(), "quat": gq}, obstacles=obs, other_spheres=osph, attach=att)

    def align(obs, cup_box, q, osph, tcp, gq, r):
        att, _ = lid_held(r); rel = np.asarray(r["lid"]["pose"]["pos"]) - np.asarray(r["object_pose"]["pos"])
        d = -rel.copy(); d[2] = ns["LID_ALIGN_ABOVE_M"] - rel[2]
        return svc.plan_waypoints(side=side, q_start=q, waypoints=[{"pos": (tcp + d).tolist(), "quat": gq}], obstacles=obs, other_spheres=osph, attach=att)

    def seat(obs, cup_box, q, osph, tcp, gq, r):
        att, _ = lid_held(r, support=[cup_box["name"]]); rel = np.asarray(r["lid"]["pose"]["pos"]) - np.asarray(r["object_pose"]["pos"])
        return svc.plan_waypoints(side=side, q_start=q, waypoints=[{"pos": (tcp - np.array([0, 0, rel[2] - 0.001])).tolist(), "quat": gq}], obstacles=obs, other_spheres=osph, attach=att)
    run("lift", first["lid_lift"], lift); run("carry", first["lid_carry"], carry)
    run("align", first["lid_align_descend"], align); run("seat", first["lid_seat"], seat)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float)); print("LID_DONE", flush=True)


if __name__ == "__main__":
    main()
