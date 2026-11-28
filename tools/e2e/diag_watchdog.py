"""Harness watchdog for the e2e diagnostic cafe run (run_cafe.ps1 -Watchdog). It is the EXPERIMENT supervisor, not a robot: it reads
simulator truth (live/scoring/robots_truth.jsonl, live/scenario.jsonl) only to decide when the experiment stops and to log what it saw;
nothing it reads reaches any robot, team or the shared canvas.

Stop (writes live/STOP and live/STOP_REASON.json) on:
  * safety violation: a robot base centre within contact distance of a person (go2 0.33 m, g1 0.40 m), or under a table footprint
    for more than 5 s sim (go2 only; go2team_1 walked under table_c);
  * no progress for --stall s sim (default 900): no team journal / host journal growth and no robot moved more than 0.10 m;
  * --max-sim s sim total (default 2700 = 45 min).
Logs (live/watchdog_events.jsonl, never stops on these): clearance breaches below the 0.5 m stop disk (robot body edge to person,
deduped per robot+person per 10 s), robot falls (g1 base z < 0.45 m, go2 z < 0.15 m), stalls per team.
"""
import argparse, json, os, time
from pathlib import Path

SEM = Path(__file__).resolve().parents[2] / "envs" / "coffee_lab" / "maps" / "coffee_lab_semantic.json"
_sem = json.loads(SEM.read_text(encoding="utf-8"))
# static people from the layout (guest_1 is replaced by the arriving customer: its position comes from live/scenario.jsonl)
PEOPLE_STATIC = {p["id"]: p["pos"][:2] for p in _sem["people"] if p["id"] != "guest_1"}
# tables: half extents from size [x, y] at yaw 0, swapped at yaw 90 (seats e/w at yaw 0, s/n at yaw 90)
TABLES = {}
for _t in _sem["delivery_tables"]:
    _hx, _hy = _t["size"][0] / 2, _t["size"][1] / 2
    if int(round(_t["yaw_deg"])) % 180 == 90:
        _hx, _hy = _hy, _hx
    TABLES[_t["id"]] = (_t["centre"][0], _t["centre"][1], _hx, _hy)
CONTACT = {"go2": 0.33, "g1": 0.40}   # centre-to-centre: person ~0.20 m + go2 half-width 0.13 / g1 0.20
BODY_R = {"go2": 0.35, "g1": 0.30}
FALL_Z = {"go2": 0.15, "g1": 0.45}


def tail_json(p: Path, nbytes=4096):
    try:
        with open(p, "rb") as f:
            f.seek(0, 2); n = f.tell(); f.seek(max(0, n - nbytes))
            lines = f.read().decode("utf-8", "ignore").strip().splitlines()
        return json.loads(lines[-1]) if lines else None
    except Exception:
        return None


def guest_xy(scen: Path):
    xy = None
    try:
        for line in scen.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            if e.get("kind") in ("customer_pose", "customer_seated") and e.get("xy"):
                xy = e["xy"]
    except Exception:
        pass
    return xy


def under_table(x, y):
    for tid, (cx, cy, hx, hy) in TABLES.items():
        if abs(x - cx) < hx - 0.05 and abs(y - cy) < hy - 0.05:
            return tid
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--host-pid", type=int, default=0)
    ap.add_argument("--max-sim", type=float, default=2700.0); ap.add_argument("--stall", type=float, default=900.0)
    a = ap.parse_args()
    run = Path(a.run); live = run / "live"; out = live / "watchdog_events.jsonl"

    def ev(kind, **kw):
        kw.update(kind=kind, wall=round(time.time(), 3))
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(kw) + "\n")

    def alive():
        if not a.host_pid:
            return True
        try:                                   # Windows: OpenProcess + GetExitCodeProcess (os.kill would terminate it)
            import ctypes
            k = ctypes.windll.kernel32; h = k.OpenProcess(0x1000, False, a.host_pid)
            if not h:
                return False
            code = ctypes.c_ulong(); k.GetExitCodeProcess(h, ctypes.byref(code)); k.CloseHandle(h)
            return code.value == 259           # STILL_ACTIVE
        except Exception:
            return not (live / "host_report.json").exists()

    def stop(reason, **kw):
        (live / "STOP_REASON.json").write_text(json.dumps(dict(reason=reason, **kw), indent=1), encoding="utf-8")
        (live / "STOP").write_text("", encoding="utf-8"); ev("watchdog_stop", reason=reason, **kw)

    ev("watchdog_start", max_sim=a.max_sim, stall=a.stall, note="harness only; truth never reaches robots")
    last_sizes, anchor, last_prog_t, last_breach, fallen, under_since = {}, {}, 0.0, {}, set(), {}
    while alive() and not (live / "STOP").exists():
        time.sleep(5)
        rec = tail_json(live / "scoring" / "robots_truth.jsonl")
        if not rec:
            continue
        t = float(rec.get("sim_t") or 0.0); robots = rec.get("robots") or {}
        people = dict(PEOPLE_STATIC); g = guest_xy(live / "scenario.jsonl")
        if g: people["guest_1"] = g
        # progress: journals growing or robots moving
        sizes = {}
        for p in list((run / "teams").glob("local/*/team_journal.jsonl")) + [live / "host_journal.jsonl"]:
            try: sizes[str(p)] = p.stat().st_size
            except OSError: pass
        moved = False
        for rid, xyz in robots.items():
            if not xyz: continue
            a0 = anchor.get(rid)
            if a0 is None or ((xyz[0] - a0[0]) ** 2 + (xyz[1] - a0[1]) ** 2) ** 0.5 > 0.10:
                anchor[rid] = xyz; moved = moved or a0 is not None
        if moved or sizes != last_sizes:
            last_prog_t = t
        last_sizes = sizes
        # safety
        for rid in ("go2", "g1"):
            xyz = robots.get(rid)
            if not xyz: continue
            if xyz[2] < FALL_Z[rid] and rid not in fallen:
                fallen.add(rid); ev("robot_fall", robot=rid, sim_t=t, z=round(xyz[2], 3))
            for pid, pxy in people.items():
                dd = ((xyz[0] - pxy[0]) ** 2 + (xyz[1] - pxy[1]) ** 2) ** 0.5
                if dd < CONTACT[rid]:
                    stop("safety_contact", robot=rid, person=pid, sim_t=t, dist_m=round(dd, 3)); break
                edge = dd - BODY_R[rid]
                if edge < 0.5 and t - last_breach.get((rid, pid), -1e9) > 10.0:
                    last_breach[(rid, pid)] = t; ev("clearance_breach", robot=rid, person=pid, sim_t=t, centre_dist_m=round(dd, 3), edge_m=round(edge, 3))
            if (live / "STOP").exists(): break
            if rid == "go2":
                tb = under_table(xyz[0], xyz[1])
                if tb:
                    under_since.setdefault(tb, t)
                    if t - under_since[tb] > 5.0:
                        stop("safety_under_table", robot=rid, table=tb, sim_t=t, since=under_since[tb]); break
                else:
                    under_since.clear()
        if (live / "STOP").exists(): break
        if t >= a.max_sim:
            stop("sim_limit", sim_t=t); break
        if t - last_prog_t >= a.stall:
            stop("no_progress", sim_t=t, last_progress_sim_t=last_prog_t); break
    ev("watchdog_end")


if __name__ == "__main__":
    main()
