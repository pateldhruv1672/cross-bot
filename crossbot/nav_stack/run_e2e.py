"""End-to-end navigation test on the DGX Spark without Isaac: for each robot, map the test lab with slam_toolbox while
following a tour, save the pose graph, relaunch in localization mode from a different start pose and run a 4-waypoint
mission. Writes runs/nav2/<stamp>/<robot>_{mapping,localization}.json (+ .npz with map and trajectory) and summary.json.

    source /opt/ros/jazzy/setup.bash
    /usr/bin/python3 -m crossbot.nav_stack.run_e2e --robots go2 g1

Uses ROS_DOMAIN_ID=61 and localhost-only discovery so it does not disturb other ROS graphs on the machine. Every
process it starts runs in its own process group and is stopped at the end (bounded by --timeout per phase).
"""
from __future__ import annotations
import argparse, json, os, signal, subprocess, sys, time
from pathlib import Path

from .metrics import world_to_map
from .profiles import REPO

MAP_START = (1.0, 1.0, 0.0)
TOUR = [(5.5, 1.2, 0.0), (11.3, 2.0, 1.57), (11.3, 4.6, 1.57), (8.5, 5.2, 3.14), (5.0, 5.6, 3.14), (1.0, 4.2, -1.57)]
LOC_START = (2.0, 2.0, 1.57)
MISSION = [(11.0, 3.4, 0.0), (8.0, 5.2, 3.14), (4.5, 1.2, 3.14), (1.5, 4.5, 1.57)]


def fmt(poses):
    return ";".join(",".join(f"{v:.4f}" for v in p) for p in poses)


def env():
    e = dict(os.environ)
    e["ROS_DOMAIN_ID"] = e.get("NAV_TEST_DOMAIN_ID", "61")
    e["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    e["PYTHONPATH"] = str(REPO) + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
    e["PYTHONUNBUFFERED"] = "1"
    return e


def stop(p: subprocess.Popen, grace: float = 15.0):
    if p.poll() is not None:
        return
    for sig, wait in ((signal.SIGINT, grace), (signal.SIGTERM, 5.0), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def phase(robot, name, launch_args, mission_args, outdir: Path, timeout: float):
    log = open(outdir / f"{robot}_{name}_launch.log", "w")
    cmd = ["ros2", "launch", str(REPO / "launch" / f"nav_{robot}.launch.py"), "sim:=true"] + launch_args
    lp = subprocess.Popen(cmd, cwd=REPO, env=env(), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        time.sleep(3.0)
        mcmd = [sys.executable, "-m", "crossbot.nav_stack.mission", "--robot", robot, "--phase", name,
                "--out", str(outdir / f"{robot}_{name}.json"), "--timeout", str(timeout)] + mission_args
        mlog = open(outdir / f"{robot}_{name}_mission.log", "w")
        mp = subprocess.Popen(mcmd, cwd=REPO, env=env(), stdout=mlog, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            mp.wait(timeout=timeout + 120)
        except subprocess.TimeoutExpired:
            stop(mp)
        f = outdir / f"{robot}_{name}.json"
        return json.loads(f.read_text()) if f.exists() else {"robot": robot, "phase": name, "error": f"no result, see {mlog.name}"}
    finally:
        stop(lp)
        log.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", nargs="+", default=["go2", "g1"])
    ap.add_argument("--out", default="")
    ap.add_argument("--timeout", type=float, default=420.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rviz", action="store_true", help="show each run in RViz (needs DISPLAY)")
    ap.add_argument("--map-start", default="", help="x,y,yaw lab pose where mapping starts (default 1,1,0)")
    ap.add_argument("--mapping-only", action="store_true", help="skip the localization phase")
    ap.add_argument("--cloud-dropout", default="", help="t0,duration: test-world lidar dropout in sim seconds (stop-on-stale-scan test)")
    a = ap.parse_args(argv)
    busy = subprocess.run(["pgrep", "-f", "crossbot.nav_stack.world_node"], capture_output=True, text=True).stdout.split()
    if busy:
        raise SystemExit(f"a navigation test world is already running (pids {busy}); stop it with crossbot/nav_stack/cleanup.sh")
    outdir = Path(a.out) if a.out else REPO / "runs" / "nav2" / time.strftime("%Y%m%d_%H%M%S")
    outdir.mkdir(parents=True, exist_ok=True)
    summary = {}
    extra = (["rviz:=true"] if a.rviz else []) + ([f"cloud_dropout:={a.cloud_dropout}"] if a.cloud_dropout else [])
    map_start = tuple(float(v) for v in a.map_start.split(",")) if a.map_start else MAP_START
    for r in a.robots:
        prefix = outdir / f"{r}_map"
        m = phase(r, "mapping", [f"seed:={a.seed}", f"start_x:={map_start[0]}", f"start_y:={map_start[1]}", f"start_yaw:={map_start[2]}",
                                 "slam_mode:=mapping"] + extra,
                  ["--map-origin", fmt([map_start]), "--waypoints", fmt(TOUR), "--save-map", str(prefix)], outdir, a.timeout)
        if a.mapping_only:
            summary[r] = {"mapping": m}
            (outdir / "summary.json").write_text(json.dumps(summary, indent=1))
            continue
        ms = world_to_map(LOC_START, map_start)
        l = phase(r, "localization", [f"seed:={a.seed + 1}", f"start_x:={LOC_START[0]}", f"start_y:={LOC_START[1]}",
                                      f"start_yaw:={LOC_START[2]}", "slam_mode:=localization", f"map:={prefix}",
                                      "map_start_pose:=" + ",".join(f"{v:.4f}" for v in ms)] + extra,
                  ["--map-origin", fmt([map_start]), "--waypoints", fmt(MISSION)], outdir, a.timeout)
        summary[r] = {"mapping": m, "localization": l}
        (outdir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({r: {k: {kk: v.get(kk) for kk in ("success", "path_length_m", "sim_time_s", "final_position_error_m",
                                                           "slam_pose_error_end_m", "collisions", "error")} for k, v in s.items()}
                      for r, s in summary.items()}, indent=1))
    print("results:", outdir)


if __name__ == "__main__":
    main()
