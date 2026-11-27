"""Offline replay for crossbot/robots/g1/curobo_arms.py (cuRobo env, no Isaac): attempt 13 r2 and walk-in r1 stance raises.

For each run, at the start of the pre-grasp raise (first 'pre_pick' row of the 50 Hz log):
  start joints   q_upper of that row (recorded joint states); goal = the run's IK raise target q_to (raise_start event)
  torso pose     truth pelvis pose x URDF pelvis->torso_link at the recorded waist joints (scoring frame)
  world (plan)   tray floor + walls at the ROBOT's perceived tray pose (the run's 'perceived' event); station top: the layout slab
                 (head-depth frames were not recorded in these runs, so the plane fit is replaced by the slab it would measure)
  scoring        official STL meshes of every arm / hand link (unitree_ros) posed by URDF FK vs the TRUTH station slab and tray
                 walls (truth tray pose from the run's 2 Hz truth samples)
Compared: (a) the executed IK raise (recorded joints until the run stopped), (b) the full IK raise as commanded (linear joint
interpolation q_from -> q_to, what the next 7.6-8.6 s would have done), (c) the cuRobo plan to the same wrist poses.
Also: sphere coverage of the meshes (gap between mesh surface and the fitted spheres) and the plan latency.
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import importlib.util as _ilu


def _load(name, rel):          # by file: the package __init__ (crossbot.robots) needs pydantic, absent from the cuRobo env
    spec = _ilu.spec_from_file_location(name, ROOT / rel); m = _ilu.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


import types as _types
_pkg = _types.ModuleType("g1pkg"); _pkg.__path__ = [str(ROOT / "crossbot/robots/g1")]; sys.modules["g1pkg"] = _pkg
_M = _load("g1pkg.model", "crossbot/robots/g1/model.py"); G1Model = _M.G1Model; rpy_matrix = _M.rpy_matrix
_IK = _load("g1pkg.ik", "crossbot/robots/g1/ik.py")           # the G1's own damped-least-squares IK (the baseline)
CA = _load("g1_curobo_arms", "crossbot/robots/g1/curobo_arms.py")

LINKS_SCORED_PREFIX = ("left_", "right_")
STATION = {"centre": [5.45, 11.25], "size": [1.83, 0.91, 0.04], "top": 0.784}      # setup_station_lowered.json + layout


def quat_xyzw_R(q):
    x, y, z, w = q; return CA.quat_wxyz_R([w, x, y, z])


def link_points(model, n_per=1500):
    import trimesh
    out = {}
    import xml.etree.ElementTree as ET
    r = ET.parse(CA.URDF).getroot()
    for l in r.findall("link"):
        name = l.get("name")
        if not name.startswith(LINKS_SCORED_PREFIX):
            continue
        for c in l.findall("collision"):
            m = c.find("geometry/mesh")
            if m is None:
                continue
            mesh = trimesh.load(CA.MESH_ROOT / m.get("filename"), force="mesh")
            o = c.find("origin"); xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            P = np.vstack([mesh.vertices, trimesh.sample.sample_surface(mesh, n_per, seed=0)[0]])
            P = P @ rpy_matrix(*rpy).T + np.asarray(xyz)
            out[name] = np.vstack([out[name], P]) if name in out else P
    return out


def posed_points(model, LP, qd, base="torso_link"):
    allp = []
    for ln, P in LP.items():
        T = model.transform(base, ln, qd); allp.append(P @ T[:3, :3].T + T[:3, 3])
    return np.vstack(allp)


def mesh_clearance(model, LP, Q, boxes, step=1):
    best = (1e9, None, -1)
    for i in range(0, len(Q), step):
        qd = dict(zip(CA.JOINTS, Q[i])); P = posed_points(model, LP, qd)
        for b in boxes:
            d = float(CA.box_sdf(P, b).min())
            if d < best[0]:
                best = (d, b["name"], i)
    return {"min_m": round(best[0], 4), "box": best[1], "at_index": best[2], "n": len(Q)}


def world_to_torso(row, model):
    tr = row["truth_scoring_only"]["root"]; T_wp = np.eye(4); T_wp[:3, :3] = quat_xyzw_R(tr[3:7]); T_wp[:3, 3] = tr[:3]
    qw = {k: v for k, v in row["q_upper"].items() if k.startswith("waist")}
    return np.linalg.inv(T_wp @ model.transform("pelvis", "torso_link", qw))


def T_from_xyzyaw(p, yaw_deg):
    T = np.eye(4); c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; T[:3, 3] = p; return T


def run(name, hirate, result, svc, model, LP, out):
    rows = [json.loads(l) for l in open(hirate)]; res = json.load(open(result))
    pp = [r for r in rows if r.get("phase") == "pre_pick" and "q_upper" in r]
    r0 = pp[0]; ev = {e.get("kind"): e for e in res["events"] if e.get("kind") in ("raise_start", "perceived")}
    q_from = np.array([r0["q_upper"][n] for n in CA.JOINTS]); qt = ev["raise_start"]["q_to"]; q_to = np.array(qt["left"] + qt["right"])
    T_tw = world_to_torso(r0, model)
    tru = min(res["truth"], key=lambda s: abs(s["t"] - r0["t"]) if s.get("tray") else 1e9)
    T_tray_true = T_tw @ np.asarray(tru["tray"], float)
    pe = ev["perceived"]; T_tray_perc = T_tw @ T_from_xyzyaw(pe["tray_world_est"], pe["yaw_deg"])
    up = T_tw[:3, 2]                                                  # world vertical in the torso frame (the torso pitches)
    hx = T_tw[:3, :3] @ np.r_[np.linalg.inv(T_tw)[:2, 0], 0.0]; hx /= np.linalg.norm(hx)     # robot heading (horizontal) in torso
    T_tray_tag = T_tray_true.copy(); T_tray_tag[:3, 3] -= 0.03 * hx                          # tag-3 error 3.1 cm (walk-in 2), toward the robot
    sl = np.eye(4); sl[:3, 3] = [STATION["centre"][0], STATION["centre"][1], STATION["top"] - STATION["size"][2] / 2]
    slab = CA.box("station_top", T_tw @ sl, STATION["size"])
    score_boxes = [b for b in CA.tray_boxes(T_tray_true) if b["name"] != "tray_floor"] + [slab]
    worlds = {"perceived_sam3": CA.world_from_sensors(T_tray_perc, station_top=slab)[0],
              "tag3_err3cm": CA.world_from_sensors(T_tray_tag, station_top=slab)[0],
              "truth_tray": CA.world_from_sensors(T_tray_true, station_top=slab)[0]}
    executed = np.array([[r["q_upper"][n] for n in CA.JOINTS] for r in pp])
    k = svc.kin(q_to[None])[0]["tools"]
    goal0 = {f: {"pos": k[f][0].tolist(), "quat_wxyz": k[f][1].tolist()} for f in CA.TOOL_FRAMES}
    rec = {"run": name, "raise_start_t": r0["t"], "stopped_t": pp[-1]["t"], "q_from": q_from.round(4).tolist(), "q_to": q_to.round(4).tolist(),
           "tray_perception_err_m": round(float(np.linalg.norm(T_tray_perc[:3, 3] - T_tray_true[:3, 3])), 4),
           "pelvis_to_edge_m": round(10.795 - float(r0["truth_scoring_only"]["root"][1]), 3),
           "ik_executed_mesh_truth": mesh_clearance(model, LP, executed, score_boxes, step=2), "cases": []}
    ik = {s: _IK.ArmIK(s, model) for s in ("left", "right")}
    for d in (0.0, 0.08, 0.12):
        S = np.eye(4); S[:3, 3] = d * hx
        sb = [dict(b, pos=(S @ np.r_[b["pos"], 1.0])[:3].tolist()) for b in score_boxes]
        start_mesh = mesh_clearance(model, LP, q_from[None], sb)
        for h in (0.0, 0.05):
            gh = {f: dict(v, pos=(np.asarray(v["pos"]) + d * hx + h * up).tolist()) for f, v in goal0.items()}
            qs, ok_ik = [], True
            for s, f, sl_ in (("left", CA.TOOL_FRAMES[0], slice(0, 7)), ("right", CA.TOOL_FRAMES[1], slice(7, 14))):
                Tg = np.eye(4); Tg[:3, :3] = CA.quat_wxyz_R(gh[f]["quat_wxyz"]); Tg[:3, 3] = gh[f]["pos"]
                q_, inf = ik[s].solve(Tg, q0=q_to[sl_], iters=400); qs.append(q_); ok_ik &= inf["pos_err"] < 0.003
            qik = np.concatenate(qs)
            cmd = np.array([(1 - a) * q_from + a * qik for a in np.linspace(0, 1, 151)])
            case = {"stance_back_m": d, "goal_lift_m": h, "start_mesh_truth": start_mesh,
                    "ik_linear_raise_mesh_truth": dict(mesh_clearance(model, LP, cmd, sb, step=1), ik_ok=bool(ok_ik)), "curobo": {}}
            for wn, w in worlds.items():
                wpl = [dict(b, pos=(S @ np.r_[b["pos"], 1.0])[:3].tolist()) for b in w]
                p = svc.plan("pre_grasp", q_from, gh, wpl); lat = [p.get("latency_s")]
                p2 = svc.plan("pre_grasp", q_from, gh, wpl); lat.append(p2.get("latency_s"))
                pr = {k_: v for k_, v in p.items() if k_ in ("status", "why", "duration_s", "max_joint_speed", "clearance", "segments", "escape")}
                pr["latency_s"] = lat
                Qp = p.get("q")
                if Qp:
                    Qp = np.asarray(Qp); ne = (p.get("escape") or {}).get("rows", 0)
                    if ne:
                        pr["mesh_escape_truth"] = mesh_clearance(model, LP, Qp[:ne], sb, step=max(1, ne // 60))
                    pr["mesh_main_truth"] = mesh_clearance(model, LP, Qp[ne:], sb, step=max(1, (len(Qp) - ne) // 150))
                    fk_end = svc.kin(Qp[-1:])[0]["tools"]
                    pr["goal_err_mm"] = max(round(1e3 * float(np.linalg.norm(fk_end[f][0] - np.asarray(gh[f]["pos"]))), 1) for f in CA.TOOL_FRAMES)
                    np.save(out / f"{name}_back{int(d*100)}_lift{int(h*100)}_{wn}_q.npy", Qp)
                case["curobo"][wn] = pr
            rec["cases"].append(case)
    return rec


def coverage(svc, model, LP, q):
    S = svc.kin(np.asarray(q)[None])[0]["spheres"]; qd = dict(zip(CA.JOINTS, q)); gaps = {}
    for ln, P in LP.items():
        T = model.transform("torso_link", ln, qd); W = P @ T[:3, :3].T + T[:3, 3]
        d = (np.linalg.norm(W[:, None, :] - S[None, :, :3], axis=-1) - S[None, :, 3]).min(1)
        gaps[ln] = round(float(np.percentile(d, 99)) * 1e3, 1), round(float(d.max()) * 1e3, 1)
    return gaps


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--evidence", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); E = Path(a.evidence)
    model = G1Model(); t0 = time.time(); svc = CA.G1ArmsService(); LP = link_points(model)
    R = {"service_warmup_s": round(svc.warmup_s, 1), "mesh_links": len(LP)}
    runs = [("attempt13_r2", E / "retry13/g1pick13_r2_hirate.jsonl", E / "retry13/g1pick13_r2_result.json"),
            ("walkin_r1", E / "walkin/g1walkin_r1_hirate.jsonl", E / "walkin/g1walkin_r1_result.json"),
            ("attempt15_r1", E / "retry15/g1pick15_r1_hirate.jsonl", E / "retry15/g1pick15_r1_result.json")]
    R["runs"] = [run(n, h, r, svc, model, LP, out) for n, h, r in runs]
    R["sphere_coverage_mm_p99_max"] = coverage(svc, model, LP, np.array(R["runs"][0]["q_from"]))
    (out / "replay.json").write_text(json.dumps(R, indent=1, default=str)); print(json.dumps(R, default=str)[:6000])
