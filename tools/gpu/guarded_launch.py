"""Guarded Isaac launch (issue #68): pre-launch VRAM check -> child process -> 5 s VRAM sampler -> label-free OOM screen.

Wraps ANY launcher without editing it (datagen collect.py / multitable.py on the datagen branches, the perception
capture harnesses, the pilot):

    python tools/gpu/guarded_launch.py --launcher datagen --out runs/x [--max-wall 600] -- C:/isaac-sim/python.bat tools/datagen/collect.py ...

Writes beside the run logs: vram_precheck.json, vram.csv, stdout.log (wrapper UTC prefix per line), stderr.log (raw;
Kit lines carry their own ISO timestamps), oom_screen.json, guarded_launch.json. Exit 3 = refused by the guard,
otherwise the child's exit code (or 124 when stopped at --max-wall).
"""
from __future__ import annotations
import argparse, json, os, platform, signal, subprocess, sys, threading, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from crossbot.sim import vram_guard as VG  # noqa: E402


def _pump(stream, path, prefix):
    with open(path, "a", encoding="utf-8", errors="replace") as f:
        for raw in iter(stream.readline, b""):
            line = raw.decode("utf-8", errors="replace")
            f.write((VG._utc() + "\t" + line) if prefix else line); f.flush()


def _kill_tree(p):
    if platform.system() == "Windows":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    else:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM); time.sleep(5); os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def main(argv=None, run=VG._default_run, popen=subprocess.Popen):
    ap = argparse.ArgumentParser()
    ap.add_argument("--launcher", required=True, help="datagen | perception | pilot | <name>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-wall", type=float, default=0.0, help="stop the child tree after this many seconds (0 = never)")
    ap.add_argument("--period", type=float, default=None)
    ap.add_argument("--policy", default=None, help="alternative policy JSON (default configs/gpu/vram_guard.json)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("missing child command after --")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pol = VG.load_policy(a.policy) if a.policy else VG.load_policy()
    d = VG.prelaunch(a.launcher, run=run, policy=pol)
    (out / "vram_precheck.json").write_text(json.dumps(d, indent=1))
    print("VRAM_GUARD " + json.dumps({k: d.get(k) for k in ("launcher", "launch", "status", "reasons")}), flush=True)
    summary = {"launcher": a.launcher, "cmd": cmd, "precheck": d["status"], "launch": d["launch"]}
    if not d["launch"]:
        summary["rc"] = 3; (out / "guarded_launch.json").write_text(json.dumps(summary, indent=1)); return 3
    kw = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
    if platform.system() != "Windows":
        kw["start_new_session"] = True
    t0 = time.time(); p = popen(cmd, **kw)
    th = [threading.Thread(target=_pump, args=(p.stdout, out / "stdout.log", True), daemon=True),
          threading.Thread(target=_pump, args=(p.stderr, out / "stderr.log", False), daemon=True)]
    [t.start() for t in th]
    s = VG.VramSampler(out / "vram.csv", a.period or float(pol.get("sampler_period_s", 5.0)), run=run, alive=lambda: p.poll() is None)
    if d["status"] != "no_nvidia_smi":
        s.start()
    killed = False
    while p.poll() is None:
        if a.max_wall and time.time() - t0 >= a.max_wall:
            killed = True; _kill_tree(p); break
        time.sleep(1.0)
    rc = p.wait()
    [t.join(10) for t in th]; s.stop()
    lines = open(out / "stderr.log", encoding="utf-8", errors="replace").read().splitlines() if (out / "stderr.log").exists() else []
    scr = VG.screen_log(lines)
    (out / "oom_screen.json").write_text(json.dumps(scr, indent=1))
    summary.update({"pid": p.pid, "rc": 124 if killed else rc, "child_rc": rc, "stopped_at_max_wall": killed,
                    "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), "wall_s": round(time.time() - t0, 1),
                    "sampler_rows": s.rows, "oom_errors": scr["n_errors"], "oom_bursts": len(scr["bursts"])})
    (out / "guarded_launch.json").write_text(json.dumps(summary, indent=1))
    print("GUARDED_LAUNCH " + json.dumps(summary), flush=True)
    return summary["rc"]


if __name__ == "__main__":
    sys.exit(main())
