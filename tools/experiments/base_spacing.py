"""Base-spacing ablation CLI (issue #27). Stages 1-2 only; stage 3/4 run through the datagen collector.

  python tools/experiments/base_spacing.py screen   [--levels 0.70 0.85 1.00] [--out runs/experiments/base_spacing]
  python tools/experiments/base_spacing.py materialize [--levels ...]          # writes <out>/<level>/setup.json
  python tools/experiments/base_spacing.py ik --port 18734 [--levels ...]      # cuRobo IK + collision via planner service
  python tools/experiments/base_spacing.py freeze-scenes --task handover_to_tray --variant <v>

Every output records the station fingerprint (setup.json + layout.yaml xarm_station). Results are only comparable
within one fingerprint.
"""
from __future__ import annotations

import argparse, json, math, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from crossbot.experiments import base_spacing as B          # noqa: E402

# xArm-7 joint limits (deg), UFactory spec / official URDF
XARM7_LIMITS_DEG = [(-360, 360), (-118, 120), (-360, 360), (-11, 225), (-360, 360), (-97, 180), (-360, 360)]
TOOL_DOWN = [0.0, 1.0, 0.0, 0.0]                              # w,x,y,z: 180 deg about x, TCP z points down


STATION_ROOT = ROOT


def _station_from_ref(ref: str) -> Path:
    """Materialize setup.json, envs/coffee_lab/layout.yaml and tools/envs from a git ref (e.g. an unmerged station
    branch) into a temp dir, so the screen can be run against that station version without checking it out."""
    import subprocess, tempfile, tarfile, io
    d = Path(tempfile.mkdtemp(prefix="station_"))
    blob = subprocess.run(["git", "-C", str(ROOT), "archive", ref, "setup.json", "envs/coffee_lab/layout.yaml", "tools/envs"],
                          check=True, capture_output=True).stdout
    tarfile.open(fileobj=io.BytesIO(blob)).extractall(d)
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", ref], check=True, capture_output=True, text=True).stdout.strip()
    (d / "STATION_REF").write_text(f"{ref} {sha}")
    return d


def _geo():
    from crossbot.datagen.randomize import station_geometry
    g = station_geometry(STATION_ROOT)
    import yaml
    lay = yaml.safe_load((STATION_ROOT / "envs/coffee_lab/layout.yaml").read_text())
    hs = (lay.get("xarm_station") or {}).get("handover_spot")
    if hs:
        g["handover_spot"] = hs["pos"]
    return g


def cmd_screen(a, cfg, setup):
    geo = _geo(); rows = []
    for s in a.levels:
        v = B.variant_setup(setup, s, cfg["independent_variable"]["max_allowed"])
        rows.append(B.screen(v, geo, cfg))
    out = {"stage": "screen", "station": B.station_fingerprint(STATION_ROOT), "station_ref": _ref_label(), "machine": geo["machine"]["pos"], "levels": rows,
           "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    _write(a, "screen.json", out)
    print(f"station {out['station']} ({out['station_ref']}) machine at {geo['machine']['pos']}")
    for r in rows:
        print(f"{r['separation_m']:.2f} m  layout={'ok' if r['layout_valid'] else 'INVALID'}  arm A={r['arm_a']}  "
              f"required out of reach: {r['required_out_of_reach'] or '-'}  marginal: {r['required_marginal'] or '-'}  problems: {r['layout_problems'] or '-'}")
    return out


def _ref_label():
    p = STATION_ROOT / "STATION_REF"
    return p.read_text().strip() if p.exists() else "working tree"


def cmd_materialize(a, cfg, setup):
    for s in a.levels:
        v = B.variant_setup(setup, s, cfg["independent_variable"]["max_allowed"])
        p = Path(a.out) / f"sep_{s:.2f}" / "setup.json"; p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(v, indent=1))
        print(p, v["arms"]["left"]["base_xy"], v["arms"]["right"]["base_xy"])


def _obstacles(geo, setup):
    top = geo["top"]; tw, td = geo["table_size"]
    m = geo["machine"]; w, d, h = m["dims"]; yaw = math.radians(m["facing"])
    q = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    return [{"name": "table", "pos": [0, 0, top - 0.02], "dims": [tw, td, 0.04]},
            # machine body behind the recess (the cup-place recess is left free so a side approach is possible)
            {"name": "machine", "pos": [m["pos"][0] - math.cos(yaw) * 0.04, m["pos"][1] - math.sin(yaw) * 0.04, top + h / 2],
             "quat": [q[0], q[1], q[2], q[3]], "dims": [d - 0.08, w, h]}]


def _poses(geo, cfg):
    """Pre-poses per target (TCP, world/station frame): top-down above buttons, handover spot and tray; a horizontal
    approach in front of the cup place (into the machine)."""
    t = B.station_targets(geo); hs = cfg["kinematic_check"]["approach_heights_m"]; P = {}
    for k, p in t.items():
        if k.startswith("button_"):
            P[k] = [{"pos": [p[0], p[1], p[2] + 0.03], "quat": TOOL_DOWN, "tag": "press_pre_3cm"}]
        elif k in ("handover_spot", "tray"):
            P[k] = [{"pos": [p[0], p[1], p[2] + 0.06 + z], "quat": TOOL_DOWN, "tag": f"grasp_pre_{int(z * 100)}cm"} for z in hs]
        elif k == "cup_place":
            yaw = math.radians(geo["machine"]["facing"]); f = np.array([math.cos(yaw), math.sin(yaw)])
            q = p[:2] + f * 0.12
            # tool z = -front (into the machine), tool x = down
            R = np.column_stack([[0, 0, -1], np.cross([-f[0], -f[1], 0], [0, 0, -1]), [-f[0], -f[1], 0]])
            from crossbot.datagen.curobo_service import R_to_quat
            P[k] = [{"pos": [float(q[0]), float(q[1]), p[2] + 0.06], "quat": R_to_quat(R).tolist(), "tag": "side_pre_12cm"}]
    return P


def cmd_ik(a, cfg, setup):
    sys.path.insert(0, str(ROOT))
    from crossbot.datagen.planner_client import Planner
    from crossbot.datagen.curobo_service import T_from, R_to_quat
    pl = Planner(port=a.port, host=a.host)
    ping = pl.ping(); geo = _geo()
    if a.planner_root and setup["arms"] != json.loads((Path(a.planner_root) / "setup.json").read_text())["arms"]:
        raise SystemExit("planner service was started with different reference bases than this setup")
    poses = _poses(geo, cfg); obst = _obstacles(geo, setup)
    home = [math.radians(v) for v in setup["home_joints_deg"]]
    res = {"stage": "ik", "station": B.station_fingerprint(STATION_ROOT), "station_ref": _ref_label(),
           "planner": {"joints": ping.get("joints", [])[:7], "code": a.planner_code}, "home_deg": setup["home_joints_deg"],
           "note": "cuRobo plan_pose from home to pre-poses (not task grasps), other arm static at home; variant bases emulated by frame mapping; no physics", "levels": []}
    for s in a.levels:
        v = B.variant_setup(setup, s, cfg["independent_variable"]["max_allowed"])
        scr = B.screen(v, geo, cfg)
        lv = {"separation_m": s, "arm_a": scr["arm_a"], "checks": []}
        for side in ("left", "right"):
            other = "right" if side == "left" else "left"
            # other arm at home, at ITS variant base: spheres from the service (reference base) mapped ref -> variant -> side's ref frame
            sph_ref = pl.spheres(side=other, q=home)
            sph_ref = sph_ref.get("result", sph_ref) if isinstance(sph_ref, dict) else sph_ref
            sph = []
            for x, y, z, r in sph_ref:
                w = np.linalg.inv(B.to_reference_frame(np.eye(4), other, v, setup)) @ np.array([x, y, z, 1.0])     # variant world
                p = B.map_point(w[:3], side, v, setup)
                sph.append([p[0], p[1], p[2], r])
            obs = []
            for o in obst:
                T = B.to_reference_frame(T_from(o["pos"], o.get("quat", [1, 0, 0, 0])), side, v, setup)
                obs.append({**o, "pos": T[:3, 3].tolist(), "quat": R_to_quat(T[:3, :3]).tolist()})
            need = [n for n, x in scr["reach"][side].items() if x["required"]]
            for name in need:
                for pz in poses.get(name, []):
                    T = B.to_reference_frame(T_from(pz["pos"], pz["quat"]), side, v, setup)
                    g = {"pos": T[:3, 3].tolist(), "quat": R_to_quat(T[:3, :3]).tolist()}
                    t0 = time.time()
                    r = pl.plan_pose(side=side, q_start=home, goal=g, obstacles=obs, other_spheres=sph, max_attempts=4)
                    row = {"arm": side, "target": name, "pose": pz["tag"], "success": bool(r.get("success")), "status": r.get("status"),
                           "plan_s": round(time.time() - t0, 2)}
                    if r.get("success"):
                        q = np.degrees(np.array(r["traj"]["q"][-1]))
                        row["joint_margin_deg"] = round(float(min(min(qi - lo, hi - qi) for qi, (lo, hi) in zip(q, XARM7_LIMITS_DEG))), 1)
                        row["final_q_deg"] = [round(float(x), 1) for x in q]
                    lv["checks"].append(row)
                    print(f"{s:.2f} {side:<5} {name:<16} {pz['tag']:<14} {'OK ' if row['success'] else 'FAIL'} {row.get('joint_margin_deg', '')} {row['status']}", flush=True)
        lv["all_required_ok"] = all(c["success"] for c in lv["checks"])
        res["levels"].append(lv)
    _write(a, "ik.json", res)
    return res


def cmd_freeze(a, cfg, setup):
    out = B.freeze_scenes(cfg, [(a.task, a.variant)], geo=_geo(), setup=setup)
    out["station"] = B.station_fingerprint(STATION_ROOT); out["station_ref"] = _ref_label()
    _write(a, f"scenes_{a.task}_{a.variant}.json", out)
    print(len(out["scenes"]), "scenes frozen", out["station"])


def _write(a, name, obj):
    p = Path(a.out); p.mkdir(parents=True, exist_ok=True)
    (p / name).write_text(json.dumps(obj, indent=1, default=str)); print("->", p / name)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["screen", "materialize", "ik", "freeze-scenes"])
    ap.add_argument("--levels", type=float, nargs="*", default=None)
    ap.add_argument("--out", default=str(ROOT / "runs" / "experiments" / "base_spacing"))
    ap.add_argument("--port", type=int, default=18734)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--task", default="handover_to_tray")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--planner-root", default=None, help="checkout the planner service was started from (checks its bases)")
    ap.add_argument("--planner-code", default="crossbot.datagen.curobo_service", help="label recorded in the output (e.g. ref@sha)")
    ap.add_argument("--station-ref", default=None, help="git ref to take setup.json/layout.yaml/tools/envs from (e.g. an unmerged station branch)")
    a = ap.parse_args(argv)
    global STATION_ROOT
    if a.station_ref:
        STATION_ROOT = _station_from_ref(a.station_ref)
    cfg = B.load_config(); setup = B.load_setup(STATION_ROOT)
    a.levels = a.levels or cfg["independent_variable"]["levels"]
    return {"screen": cmd_screen, "materialize": cmd_materialize, "ik": cmd_ik, "freeze-scenes": cmd_freeze}[a.cmd](a, cfg, setup)


if __name__ == "__main__":
    main()
